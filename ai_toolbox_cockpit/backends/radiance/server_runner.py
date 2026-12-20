"""Pure commands for Radiance, using native flags and .rad containers."""
from dataclasses import dataclass
import ipaddress
import json
import re
from pathlib import Path

from ai_toolbox_cockpit.runtime.toolboxes import upgrade_groups_for_podman
from .fleet import RadianceFleet
from .model_manager import RadianceModel, RadianceServingProfile, resolved_path, validate_rope_scaling

CONTAINER_NAME = 'radiance-cockpit-server'
SERVICE_NAME = 'radiance-cockpit.service'
SERVICE_CONTAINER = 'radiance-cockpit-service'
API_KEY_ENV = 'RADIANCE_API_KEY'
CONFIG_PATH = '/etc/radiance/radiance.yaml'


@dataclass(frozen=True)
class RadianceLaunch:
    """A reviewed container command and, for native YAML, the configuration it mounts."""
    command: list[str]
    config: str | None = None


_PROFILE_MODEL_KEYS = (
    ('ngram_placement', 'ngram-placement'),
    ('checkpoint_slots', 'checkpoint-slots'),
    ('checkpoint_policy', 'checkpoint-policy'),
    ('prefill_interleave', 'prefill-interleave'),
    ('embedding_placement', 'embedding-placement'),
    ('vision_tower_placement', 'vision-tower-placement'),
    ('host_headroom_mib', 'host-headroom-mib'),
    ('prefix_cache_mib', 'prefix-cache-mib'),
)


def _yaml_scalar(value) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(_yaml_scalar(item) for item in value) + ']'
    text = str(value)
    plain = re.fullmatch(r'[A-Za-z/][A-Za-z0-9_./:-]*|[0-9]+|[0-9]+(?:ms|s|m|h)|[0-9]+(?:\.[0-9]+){3}', text)
    if plain and text.lower() not in {'true', 'false', 'yes', 'no', 'on', 'off', 'null'}:
        return text
    return json.dumps(text)


def _yaml_sections(sections: dict) -> str:
    lines = []

    def emit(mapping: dict, indent: int) -> None:
        for key, value in mapping.items():
            if isinstance(value, dict):
                lines.append(f'{" " * indent}{key}:')
                emit(value, indent + 2)
            else:
                lines.append(f'{" " * indent}{key}: {_yaml_scalar(value)}')

    emit({key: value for key, value in sections.items() if value}, 0)
    return '\n'.join(lines) + '\n'


def container_model_path(model: RadianceModel) -> str:
    return f'/models/{model.directory}' if model.is_checkpoint else f'/models/{model.filename}'


def _model_keys(model: RadianceModel, profile: RadianceServingProfile, *, tensor_parallel: int,
                context_size: int, sessions: int, max_batched_tokens: int | None) -> dict:
    served = {
        'model': container_model_path(model),
        'tp': tensor_parallel,
        'max-num-seqs': sessions,
        'max-model-len': context_size,
    }
    if model.task == 'chat':
        served['kv-cache-dtype'] = model.kv_cache_dtype
    for field, key in _PROFILE_MODEL_KEYS:
        value = getattr(profile, field)
        if value is not None:
            served[key] = value
    if max_batched_tokens is not None:
        served['max-num-batched-tokens'] = max_batched_tokens
    return served


def _server_level(port: int, api_key_env: str | None) -> dict:
    server = {'host': '0.0.0.0', 'port': port}
    if api_key_env:
        server['api-key-env'] = api_key_env
    return server


def build_radiance_config(*, model: RadianceModel, profile: RadianceServingProfile,
                          port: int, tensor_parallel: int,
                          context_size: int, sessions: int, max_batched_tokens: int | None,
                          depth: int | str, vision_enabled: bool, thinking_effort: str,
                          api_key_env: str | None, placement: str | None = None,
                          rope_scaling: str | None = None, host_pool_mib: int | None = None,
                          gpu_memory_mib: int | None = None) -> str:
    """Return the native Radiance YAML for one model."""
    served = _model_keys(model, profile, tensor_parallel=tensor_parallel, context_size=context_size,
                         sessions=sessions, max_batched_tokens=max_batched_tokens)
    if model.config_format == 'yaml':
        # The same settings the rad-yaml command line passes for these models.
        served['tp-wire'] = 'exact'
        served['placement'] = placement or profile.placement
        served.setdefault('ngram-placement', profile.ngram_placement or model.ngram_placement)
    if rope_scaling is not None and rope_scaling != 'none':
        served['rope-scaling'] = rope_scaling
    if host_pool_mib is not None:
        served['host-pool-mib'] = host_pool_mib
    if gpu_memory_mib is not None:
        served['gpu-memory-mib'] = gpu_memory_mib
    if model.speculation != 'none' and depth != 'auto':
        served['num-speculative-tokens'] = depth
    if model.vision and not vision_enabled:
        served['mm-max-patches'] = 0
    if model.task == 'chat' and thinking_effort != 'auto':
        served['reasoning-effort'] = thinking_effort
    memory = {} if profile.gpu_headroom_mib is None else {'gpu-headroom-mib': profile.gpu_headroom_mib}
    scheduler = {} if profile.load_timeout_s is None else {'load-timeout': f'{profile.load_timeout_s}s'}
    return _yaml_sections({'server': _server_level(port, api_key_env), 'memory': memory,
                           'scheduler': scheduler, 'models': {model.config_name: served}})


def build_fleet_config(*, fleet: RadianceFleet, models: dict[str, RadianceModel],
                       port: int, api_key_env: str | None,
                       context_sizes: dict[str, int] | None = None,
                       sessions: dict[str, int] | None = None) -> str:
    """Return the native Radiance YAML for a fleet of models in one process."""
    context_sizes = context_sizes or {}
    sessions = sessions or {}
    for value in context_sizes.values():
        if type(value) is not int or value < 1:
            raise ValueError('Context must be a positive integer.')
    entries = {}
    for member in fleet.members:
        model = models[member.model_id]
        profile = model.serving_profile(member.profile)
        if member.tensor_parallel != profile.tensor_parallel:
            raise ValueError(f'{model.name} uses {profile.tensor_parallel} GPU(s) in this fleet profile.')
        requests = sessions.get(member.model_id, member.sessions or profile.default_sessions)
        if type(requests) is not int or not 1 <= requests <= profile.max_sessions:
            raise ValueError(f'{model.name} concurrent requests must be between 1 and {profile.max_sessions}.')
        keys = _model_keys(
            model, profile, tensor_parallel=member.tensor_parallel,
            context_size=context_sizes.get(member.model_id) or member.context_size or profile.context_size or model.context_size,
            sessions=requests,
            max_batched_tokens=member.max_batched_tokens or profile.max_batched_tokens)
        served = {'model': keys.pop('model'), 'tp': keys.pop('tp')}
        if member.cards:
            served['cards'] = list(member.cards)
        if member.pin:
            served['pin'] = True
        served['priority'] = member.priority
        if member.idle_unload:
            served['ttl'] = member.idle_unload
        if not member.pin:
            # Unload instead of parking weights in host RAM.
            served['park'] = {'ram': 'never'}
        if model.speculation != 'none' and model.draft_tokens != 'auto':
            keys['num-speculative-tokens'] = model.draft_tokens
        entries[model.config_name] = {**served, **keys}
    memory = {} if fleet.gpu_headroom_mib is None else {'gpu-headroom-mib': fleet.gpu_headroom_mib}
    scheduler = {}
    if fleet.load_timeout_s is not None:
        scheduler['load-timeout'] = f'{fleet.load_timeout_s}s'
    if fleet.swap_hold_s is not None:
        scheduler['swap-hold'] = f'{fleet.swap_hold_s}s'
    return _yaml_sections({'server': _server_level(port, api_key_env), 'memory': memory,
                           'scheduler': scheduler, 'models': entries})


def _validate_platform(platform_id: str, models) -> None:
    if platform_id not in {'r9700', 'strix-halo'} or any(platform_id not in model.platforms for model in models):
        raise ValueError('Select a Radiance model profile for this platform.')


def _validate_container(engine: str, image: str, host: str, port: int):
    if engine not in {'podman', 'docker'}:
        raise ValueError('Select Podman or Docker.')
    if not image or image.startswith('-'):
        raise ValueError('Select the Radiance toolbox image.')
    host = '127.0.0.1' if host == 'localhost' else host
    try:
        address = ipaddress.ip_address(host)
    except ValueError as error:
        raise ValueError('Host must be an IP address or localhost.') from error
    if not 1 <= port <= 65535:
        raise ValueError('Port must be between 1 and 65535.')
    return f'[{address}]' if address.version == 6 else str(address)


def _native_command(*, engine: str, image: str, engine_args: list[str], bind: str, port: int,
                    mounts: list[tuple[Path, str]], config_file: Path, api_key_env: str | None,
                    container_name: str = CONTAINER_NAME) -> list[str]:
    command = [engine, 'run', '--rm', '-it', '--init', '--name', container_name]
    command.extend(upgrade_groups_for_podman(engine, list(engine_args)))
    if engine == 'podman':
        command += ['--security-opt', 'label=disable', '--userns=keep-id']
    command += ['-p', f'{bind}:{port}:{port}']
    for source, target in mounts:
        command += ['-v', f'{source}:{target}:ro']
    command += ['-v', f'{Path(config_file).expanduser().resolve()}:{CONFIG_PATH}:ro']
    if api_key_env:
        command += ['-e', api_key_env]
    return command + ['--entrypoint', 'radiance', image, '--config', CONFIG_PATH]


def _complete_model_path(model: RadianceModel, model_path: Path) -> Path:
    path = model_path.expanduser().resolve()
    if model.is_checkpoint:
        if resolved_path(model, path.parent) != path:
            raise ValueError('Download or repair the complete checkpoint first.')
        return path
    if path.suffix != '.rad' or not path.is_file() or path.stat().st_size != model.size_bytes:
        raise ValueError('Download or repair the complete .rad container first.')
    return path


def build_fleet_launch(*, engine: str, image: str, engine_args: list[str], platform_id: str,
                       fleet: RadianceFleet, models: dict[str, RadianceModel],
                       model_paths: dict[str, Path], config_file: Path,
                       host: str = '127.0.0.1', port: int = 18890,
                       api_key_env: str | None = None,
                       context_sizes: dict[str, int] | None = None,
                       sessions: dict[str, int] | None = None,
                       container_name: str = CONTAINER_NAME) -> RadianceLaunch:
    _validate_platform(platform_id, models.values())
    bind = _validate_container(engine, image, host, port)
    if api_key_env is not None and api_key_env != API_KEY_ENV:
        raise ValueError(f'API keys are read from {API_KEY_ENV}.')
    mounts = []
    for member in fleet.members:
        model = models[member.model_id]
        if member.model_id not in model_paths:
            raise ValueError(f'Download or repair {model.name} in Models.')
        mounts.append((_complete_model_path(model, model_paths[member.model_id]), container_model_path(model)))
    config = build_fleet_config(fleet=fleet, models=models, port=port, api_key_env=api_key_env,
                                context_sizes=context_sizes, sessions=sessions)
    command = _native_command(engine=engine, image=image, engine_args=engine_args, bind=bind, port=port,
                              mounts=mounts, config_file=config_file, api_key_env=api_key_env,
                              container_name=container_name)
    return RadianceLaunch(command, config)


def build_server_cmd(**kwargs) -> list[str]:
    return build_server_launch(**kwargs).command


def build_server_launch(*, engine: str, image: str, engine_args: list[str],
                     platform_id: str, model: RadianceModel, model_path: Path,
                     host: str = '127.0.0.1', port: int = 18080,
                     tensor_parallel: int | None = None, serving_profile: str = 'default',
                     context_size: int | None = None,
                     sessions: int | None = None, speculation: str = 'baseline',
                     draft_tokens: int | None = None, vision_enabled: bool | None = None,
                     thinking_effort: str = 'auto', placement: str | None = None,
                     host_pool_mib: int | None = None,
                     gpu_memory_mib: int | None = None,
                     max_batched_tokens: int | None = None,
                     rope_scaling: str | None = None,
                     api_key_env: str | None = None,
                     config_file: Path | None = None,
                     container_name: str = CONTAINER_NAME,
                     shell_available: bool = True) -> RadianceLaunch:
    """Build a launch; images without a shell receive a mounted native configuration."""
    _validate_platform(platform_id, [model])
    bind = _validate_container(engine, image, host, port)
    profile = model.serving_profile(serving_profile)
    placement = profile.placement if placement is None else placement
    host_pool_mib = profile.host_pool_mib if host_pool_mib is None else host_pool_mib
    gpu_memory_mib = profile.gpu_memory_mib if gpu_memory_mib is None else gpu_memory_mib
    max_batched_tokens = profile.max_batched_tokens if max_batched_tokens is None else max_batched_tokens
    tensor_parallel = profile.tensor_parallel if tensor_parallel is None else tensor_parallel
    if type(tensor_parallel) is not int or tensor_parallel != profile.tensor_parallel:
        raise ValueError(f'This qualified profile uses {profile.tensor_parallel} GPU(s).')
    context_size = (profile.context_size or model.context_size) if context_size is None else context_size
    sessions = profile.default_sessions if sessions is None else sessions
    rope_scaling = profile.rope_scaling if rope_scaling is None else rope_scaling
    validate_rope_scaling(rope_scaling)
    if type(context_size) is not int or context_size < 1:
        raise ValueError('Context must be a positive integer.')
    if type(sessions) is not int or not 1 <= sessions <= profile.max_sessions or (
        max_batched_tokens is not None and (
            type(max_batched_tokens) is not int or not 1 <= max_batched_tokens <= context_size
        )
    ):
        raise ValueError('Invalid concurrent requests or prefill token limit.')
    thinking_effort = model.thinking_effort if thinking_effort == 'auto' else thinking_effort
    if thinking_effort not in {'auto', 'none', 'low', 'medium', 'high', 'xhigh'}:
        raise ValueError('Select a supported thinking effort.')
    if placement not in {'auto', 'all_vram'}:
        raise ValueError('Select an available weight-placement profile.')
    if host_pool_mib is not None and not 0 <= host_pool_mib <= 49152:
        raise ValueError('Invalid per-GPU pinned host-memory budget.')
    if gpu_memory_mib is not None and (type(gpu_memory_mib) is not int or gpu_memory_mib < 1):
        raise ValueError('GPU-memory budget must be a positive integer in MiB.')
    if speculation not in {'baseline', model.speculation} or (model.speculation == 'none' and speculation != 'baseline'):
        raise ValueError('The selected model does not include that drafter.')
    depth = 0 if speculation == 'baseline' else (model.draft_tokens if draft_tokens is None else draft_tokens)
    if depth == 'auto' and model.config_format != 'native-yaml':
        raise ValueError('Automatic draft tokens need a native YAML Radiance model.')
    if depth != 'auto' and (type(depth) is not int or (speculation != 'baseline' and not 1 <= depth <= 16)):
        raise ValueError('Draft tokens must be auto or an integer between 1 and 16; select Disabled to turn off speculative decoding.'
                         if model.draft_tokens == 'auto' else
                         'Draft tokens must be an integer between 1 and 16; select Disabled to turn off speculative decoding.')
    native = model.config_format == 'native-yaml' or (model.config_format == 'yaml' and not shell_available)
    if not native and not shell_available:
        raise ValueError('Select a Radiance toolbox that supports this model.')
    if api_key_env is not None and (not native or api_key_env != API_KEY_ENV):
        raise ValueError(f'API keys are read from {API_KEY_ENV} for native YAML Radiance models.')
    vision_enabled = model.vision if vision_enabled is None else vision_enabled
    if vision_enabled and not model.vision:
        raise ValueError('Image input is unavailable for this model profile.')
    path = _complete_model_path(model, model_path)
    if native:
        if config_file is None:
            raise ValueError('Select where Cockpit writes the Radiance configuration.')
        config = build_radiance_config(
            model=model, profile=profile, port=port,
            tensor_parallel=tensor_parallel, context_size=context_size, sessions=sessions,
            max_batched_tokens=max_batched_tokens, depth=depth, vision_enabled=vision_enabled,
            thinking_effort=thinking_effort, api_key_env=api_key_env, placement=placement,
            rope_scaling=rope_scaling, host_pool_mib=host_pool_mib, gpu_memory_mib=gpu_memory_mib)
        command = _native_command(engine=engine, image=image, engine_args=engine_args, bind=bind, port=port,
                                  mounts=[(path, container_model_path(model))], config_file=config_file,
                                  api_key_env=api_key_env, container_name=container_name)
        return RadianceLaunch(command, config)
    command = [engine, 'run', '--rm', '-it', '--name', container_name]
    command.extend(upgrade_groups_for_podman(engine, list(engine_args)))
    if engine == 'podman':
        command += ['--security-opt', 'label=disable', '--userns=keep-id']
    command += ['-p', f'{bind}:{port}:{port}', '-v', f'{path}:/models/model.rad:ro', image]
    if model.config_format == 'yaml':
        command += ['bash', '-c',
                    'set -e; rad-yaml \"$@\" > /tmp/radiance-cockpit.yaml; '
                    'radiance --config /tmp/radiance-cockpit.yaml --check; '
                    'exec radiance --config /tmp/radiance-cockpit.yaml',
                    'radiance-cockpit-launch']
    else:
        command += ['radiance']
    command += ['--model', '/models/model.rad', '--served-model-name',
                model.id if model.config_format == 'yaml' else model.name, '--host', '0.0.0.0',
                '--port', str(port), '--tp', str(tensor_parallel),
                '--max-model-len', str(context_size), '--max-num-seqs', str(sessions)]
    if max_batched_tokens is not None:
        command += ['--max-num-batched-tokens', str(max_batched_tokens)]
    command += ['--kv-cache-dtype', model.kv_cache_dtype,
                '--tp-wire', 'exact', '--placement', placement,
                '--ngram-placement', profile.ngram_placement or model.ngram_placement,
                ]
    if depth != 'auto':
        command += ['--num-speculative-tokens', str(depth)]
    if profile.checkpoint_slots is not None:
        command += ['--checkpoint-slots', str(profile.checkpoint_slots)]
    for field, flag in (
        ('checkpoint_policy', '--checkpoint-policy'),
        ('prefill_interleave', '--prefill-interleave'),
        ('embedding_placement', '--embedding-placement'),
        ('host_headroom_mib', '--host-headroom-mib'),
        ('prefix_cache_mib', '--prefix-cache-mib'),
    ):
        value = getattr(profile, field)
        if value is not None:
            command += [flag, str(value)]
    if rope_scaling is not None and rope_scaling != 'none':
        command += ['--rope-scaling', rope_scaling]
    if host_pool_mib is not None:
        command += ['--host-pool-mib', str(host_pool_mib)]
    if gpu_memory_mib is not None:
        command += ['--gpu-memory-mib', str(gpu_memory_mib)]
    if not vision_enabled:
        command += ['--mm-max-patches', '0']
    if thinking_effort != 'auto':
        command += ['--reasoning-effort', thinking_effort]
    return RadianceLaunch(command)


def _systemd_word(value: str) -> str:
    """Quote one ExecStart argument for systemd (specifiers and variables stay literal)."""
    text = value.replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%').replace('$', '$$')
    return f'"{text}"' if not text or any(char in text for char in ' \t\'";') else text


def build_user_service(command: list[str], *, engine_path: str, env_file: Path | None = None) -> str:
    """Return a systemd user unit that runs a reviewed Radiance container command."""
    if not command or command[0] not in {'podman', 'docker'} or command[1:2] != ['run']:
        raise ValueError('Select Podman or Docker.')
    if not engine_path.startswith('/'):
        raise ValueError('The container engine needs an absolute path.')
    args = [arg for arg in command[1:] if arg != '-it']
    if '--name' not in args or args.count('--name') != 1:
        raise ValueError('The Radiance service needs one container name.')
    args[args.index('--name') + 1] = SERVICE_CONTAINER
    engine = _systemd_word(engine_path)
    lines = [
        '[Unit]',
        'Description=Radiance server (AI Toolbox Cockpit)',
        'Wants=network-online.target',
        'After=network-online.target',
        '',
        '[Service]',
        'Type=simple',
    ]
    if env_file is not None:
        lines.append('EnvironmentFile=' + str(env_file).replace('%', '%%'))
    lines += [
        f'ExecStartPre=-{engine} rm -f {SERVICE_CONTAINER}',
        f'ExecStart={engine} ' + ' '.join(_systemd_word(arg) for arg in args),
        f'ExecStop={engine} stop -t 30 {SERVICE_CONTAINER}',
        'Restart=on-failure',
        'RestartSec=30',
        'TimeoutStopSec=60',
        '',
        '[Install]',
        'WantedBy=default.target',
        '',
    ]
    return '\n'.join(lines)

