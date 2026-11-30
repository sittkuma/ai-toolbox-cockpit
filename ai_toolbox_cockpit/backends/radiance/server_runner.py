"""Pure commands for Radiance, using native flags and .rad containers."""
import ipaddress
import json
import re
from pathlib import Path

from ai_toolbox_cockpit.runtime.toolboxes import upgrade_groups_for_podman
from .model_manager import RadianceModel, RadianceServingProfile, validate_rope_scaling

CONTAINER_NAME = 'radiance-cockpit-server'
API_KEY_ENV = 'RADIANCE_API_KEY'
CONFIG_PATH = '/tmp/radiance-cockpit.yaml'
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
    text = str(value)
    plain = re.fullmatch(r'[A-Za-z/][A-Za-z0-9_./:-]*|[0-9]+|[0-9]+s|[0-9]+(?:\.[0-9]+){3}', text)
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


def build_radiance_config(*, model: RadianceModel, profile: RadianceServingProfile,
                          model_file: str, port: int, tensor_parallel: int,
                          context_size: int, sessions: int, max_batched_tokens: int,
                          depth: int | str, vision_enabled: bool, thinking_effort: str,
                          api_key_env: str | None) -> str:
    """Return the native Radiance YAML used inside the server container."""
    served = {
        'model': model_file,
        'tp': tensor_parallel,
        'max-num-seqs': sessions,
        'max-model-len': context_size,
        'kv-cache-dtype': model.kv_cache_dtype,
    }
    for field, key in _PROFILE_MODEL_KEYS:
        value = getattr(profile, field)
        if value is not None:
            served[key] = value
    served['max-num-batched-tokens'] = max_batched_tokens
    if depth != 'auto':
        served['num-speculative-tokens'] = depth
    if model.vision and not vision_enabled:
        served['mm-max-patches'] = 0
    if thinking_effort != 'auto':
        served['reasoning-effort'] = thinking_effort
    server = {'host': '0.0.0.0', 'port': port}
    if api_key_env:
        server['api-key-env'] = api_key_env
    memory = {} if profile.gpu_headroom_mib is None else {'gpu-headroom-mib': profile.gpu_headroom_mib}
    scheduler = {} if profile.load_timeout_s is None else {'load-timeout': f'{profile.load_timeout_s}s'}
    return _yaml_sections({'server': server, 'memory': memory, 'scheduler': scheduler,
                           'models': {model.served_model_name or model.id: served}})


def build_server_cmd(*, engine: str, image: str, engine_args: list[str],
                     platform_id: str, model: RadianceModel, model_path: Path,
                     host: str = '127.0.0.1', port: int = 18080,
                     tensor_parallel: int | None = None, serving_profile: str = 'default',
                     context_size: int | None = None,
                     sessions: int | None = None, speculation: str = 'baseline',
                     draft_tokens: int | None = None, vision_enabled: bool | None = None,
                     thinking_effort: str = 'auto', placement: str = 'all_vram',
                     host_pool_mib: int | None = None,
                     max_batched_tokens: int = 2048,
                     rope_scaling: str | None = None,
                     api_key_env: str | None = None) -> list[str]:
    if platform_id != 'r9700':
        raise ValueError('This Radiance toolbox is qualified for R9700 only.')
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
    profile = model.serving_profile(serving_profile)
    tensor_parallel = profile.tensor_parallel if tensor_parallel is None else tensor_parallel
    if type(tensor_parallel) is not int or tensor_parallel != profile.tensor_parallel:
        raise ValueError(f'This qualified profile uses {profile.tensor_parallel} GPU(s).')
    context_size = (profile.context_size or model.context_size) if context_size is None else context_size
    sessions = profile.default_sessions if sessions is None else sessions
    rope_scaling = profile.rope_scaling if rope_scaling is None else rope_scaling
    validate_rope_scaling(rope_scaling)
    if type(context_size) is not int or context_size < 1:
        raise ValueError('Context must be a positive integer.')
    if type(sessions) is not int or not 1 <= sessions <= profile.max_sessions or not 1 <= max_batched_tokens <= context_size:
        raise ValueError('Invalid concurrent requests or prefill token limit.')
    if thinking_effort not in {'auto', 'none', 'low', 'medium', 'xhigh'}:
        raise ValueError('Select a supported thinking effort.')
    if placement != 'all_vram':
        raise ValueError('Select an available weight-placement profile.')
    if host_pool_mib is not None and not 0 <= host_pool_mib <= 49152:
        raise ValueError('Invalid per-GPU pinned host-memory budget.')
    if speculation not in {'baseline', model.speculation}:
        raise ValueError('The selected model does not include that drafter.')
    depth = 0 if speculation == 'baseline' else (model.draft_tokens if draft_tokens is None else draft_tokens)
    if depth == 'auto' and model.config_format != 'native-yaml':
        raise ValueError('Automatic draft tokens need a native YAML Radiance model.')
    if depth != 'auto' and (type(depth) is not int or (speculation != 'baseline' and not 1 <= depth <= 16)):
        raise ValueError('Draft tokens must be auto or an integer between 1 and 16; select Disabled to turn off speculative decoding.'
                         if model.draft_tokens == 'auto' else
                         'Draft tokens must be an integer between 1 and 16; select Disabled to turn off speculative decoding.')
    if api_key_env is not None and (model.config_format != 'native-yaml' or api_key_env != API_KEY_ENV):
        raise ValueError(f'API keys are read from {API_KEY_ENV} for native YAML Radiance models.')
    vision_enabled = model.vision if vision_enabled is None else vision_enabled
    if vision_enabled and not model.vision:
        raise ValueError('Image input is unavailable for this model profile.')
    path = model_path.expanduser().resolve()
    if path.suffix != '.rad' or not path.is_file() or path.stat().st_size != model.size_bytes:
        raise ValueError('Download or repair the complete .rad container first.')
    command = [engine, 'run', '--rm', '-it', '--name', CONTAINER_NAME]
    command.extend(upgrade_groups_for_podman(engine, list(engine_args)))
    if engine == 'podman':
        command += ['--security-opt', 'label=disable', '--userns=keep-id']
    bind = f'[{address}]' if address.version == 6 else str(address)
    if model.config_format == 'native-yaml':
        model_file = f'/models/{model.filename}'
        command += ['-p', f'{bind}:{port}:{port}', '-v', f'{path}:{model_file}:ro']
        if api_key_env:
            command += ['-e', api_key_env]
        config = build_radiance_config(
            model=model, profile=profile, model_file=model_file, port=port,
            tensor_parallel=tensor_parallel, context_size=context_size, sessions=sessions,
            max_batched_tokens=max_batched_tokens, depth=depth, vision_enabled=vision_enabled,
            thinking_effort=thinking_effort, api_key_env=api_key_env)
        return command + [image, 'bash', '-c',
                          f'set -e; printf "%s" "$1" > {CONFIG_PATH}; '
                          f'radiance --config {CONFIG_PATH} --check; '
                          f'exec radiance --config {CONFIG_PATH}',
                          'radiance-cockpit-launch', config]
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
                '--max-model-len', str(context_size), '--max-num-seqs', str(sessions),
                '--max-num-batched-tokens', str(max_batched_tokens), '--kv-cache-dtype', model.kv_cache_dtype,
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
    if not vision_enabled:
        command += ['--mm-max-patches', '0']
    if thinking_effort != 'auto':
        command += ['--reasoning-effort', thinking_effort]
    return command
