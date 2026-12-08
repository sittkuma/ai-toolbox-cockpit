"""Pinned Radiance containers, with bundled vision and drafting tensors."""
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
import math
import shutil
import sys

from ai_toolbox_cockpit.huggingface import huggingface_download_command
from ai_toolbox_cockpit.catalog import load_model_catalog
from ai_toolbox_cockpit.settings import get_backend_settings, save_backend_settings


def validate_rope_scaling(value: str | None) -> None:
    if value is None or value == 'none':
        return
    if not isinstance(value, str) or not re.fullmatch(r'yarn:[0-9]+(?:\.[0-9]+)?:[0-9]+', value):
        raise ValueError('Context scaling must be none or yarn:factor:native-context.')
    _, factor, native = value.split(':')
    if not math.isfinite(float(factor)) or float(factor) <= 0 or int(native) < 1:
        raise ValueError('YaRN factor and native context must be positive.')


def valid_draft_tokens(value) -> bool:
    return value == 'auto' or (type(value) is int and 1 <= value <= 16)


@dataclass(frozen=True)
class RadianceServingProfile:
    id: str
    name: str
    tensor_parallel: int
    max_sessions: int = 1
    checkpoint_slots: int | None = None
    description: str = ''
    context_size: int | None = None
    default_sessions: int = 1
    rope_scaling: str | None = None
    ngram_placement: str | None = None
    checkpoint_policy: str | None = None
    prefill_interleave: str | None = None
    embedding_placement: str | None = None
    host_headroom_mib: int | None = None
    prefix_cache_mib: int | None = None
    placement: str = 'all_vram'
    host_pool_mib: int | None = None
    gpu_memory_mib: int | None = None
    max_batched_tokens: int | None = 2048
    gpu_headroom_mib: int | None = None
    load_timeout_s: int | None = None
    vision_tower_placement: str | None = None

    @classmethod
    def from_entry(cls, entry: dict) -> 'RadianceServingProfile':
        if not isinstance(entry, dict):
            raise ValueError('Invalid Radiance serving profile.')
        try:
            profile = cls(**entry)
        except TypeError as error:
            raise ValueError('Invalid Radiance serving profile fields.') from error
        if not isinstance(profile.id, str) or not re.fullmatch(r'[a-z0-9][a-z0-9-]*', profile.id):
            raise ValueError('Invalid Radiance serving profile ID.')
        if not isinstance(profile.name, str) or not profile.name.strip():
            raise ValueError('Radiance serving profiles require a visible name.')
        if type(profile.tensor_parallel) is not int or profile.tensor_parallel not in {1, 2, 4}:
            raise ValueError('Invalid qualified Radiance GPU layout.')
        if type(profile.max_sessions) is not int or not 1 <= profile.max_sessions <= 16:
            raise ValueError('Invalid qualified Radiance concurrency limit.')
        if profile.checkpoint_slots is not None and (type(profile.checkpoint_slots) is not int or profile.checkpoint_slots < 1):
            raise ValueError('State checkpoint slots must be a positive integer.')
        if not isinstance(profile.description, str):
            raise ValueError('Invalid Radiance serving profile description.')
        if profile.context_size is not None and (type(profile.context_size) is not int or profile.context_size < 1):
            raise ValueError('Default context must be a positive integer.')
        if type(profile.default_sessions) is not int or not 1 <= profile.default_sessions <= profile.max_sessions:
            raise ValueError('Invalid default concurrent requests.')
        for field, choices in (
            ('ngram_placement', {'auto', 'ram', 'disk'}),
            ('checkpoint_policy', {'geometric-backoff', 'tip-only'}),
            ('embedding_placement', {'ram', 'vram'}),
            ('vision_tower_placement', {'ram', 'vram'}),
        ):
            value = getattr(profile, field)
            if value is not None and value not in choices:
                raise ValueError(f'Invalid Radiance {field}.')
        for field in ('host_headroom_mib', 'prefix_cache_mib', 'gpu_headroom_mib'):
            value = getattr(profile, field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f'Invalid Radiance {field}.')
        if profile.load_timeout_s is not None and (type(profile.load_timeout_s) is not int or profile.load_timeout_s < 1):
            raise ValueError('Invalid Radiance load timeout.')
        if profile.prefill_interleave is not None and (
            not isinstance(profile.prefill_interleave, str)
            or not re.fullmatch(r'(?:auto:)?[0-9]+', profile.prefill_interleave)
        ):
            raise ValueError('Invalid Radiance prefill interleave.')
        validate_rope_scaling(profile.rope_scaling)
        if profile.placement not in {'auto', 'all_vram'}:
            raise ValueError('Invalid Radiance weight placement.')
        if profile.host_pool_mib is not None and (
            type(profile.host_pool_mib) is not int or not 0 <= profile.host_pool_mib <= 49152
        ):
            raise ValueError('Invalid per-GPU pinned host-memory budget.')
        for field in ('gpu_memory_mib', 'max_batched_tokens'):
            value = getattr(profile, field)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f'Invalid Radiance {field}.')
        return profile


@dataclass(frozen=True)
class RadianceModel:
    id: str
    name: str
    repo: str
    revision: str
    directory: str
    filename: str
    size_bytes: int
    family: str
    speculation: str
    draft_tokens: int | str
    context_size: int
    tensor_parallel: int
    vision: bool
    ngram_placement: str = 'auto'
    max_sessions: int = 1
    serving_profiles: tuple[RadianceServingProfile, ...] = ()
    default_profile: str = 'default'
    toolbox_ids: tuple[str, ...] = ()
    config_format: str = 'cli'
    kv_cache_dtype: str = 'fp8'
    platforms: tuple[str, ...] = ('r9700',)
    thinking_effort: str = 'auto'
    served_model_name: str | None = None
    task: str = 'chat'
    files: tuple[tuple[str, int], ...] = ()

    @property
    def is_checkpoint(self) -> bool:
        """True for a Hugging Face checkpoint directory rather than one .rad file."""
        return bool(self.files)

    @property
    def config_name(self) -> str:
        return self.served_model_name or self.id

    def available_profiles(self) -> tuple[RadianceServingProfile, ...]:
        if self.default_profile != 'default':
            return self.serving_profiles
        default = RadianceServingProfile('default', f'{self.tensor_parallel} R9700 GPU(s) · up to {self.max_sessions} concurrent request{"s" if self.max_sessions != 1 else ""}',
                                         self.tensor_parallel, self.max_sessions)
        return (default, *self.serving_profiles)

    def serving_profile(self, profile_id: str = 'default') -> RadianceServingProfile:
        if profile_id == 'default':
            profile_id = self.default_profile
        for profile in self.available_profiles():
            if profile.id == profile_id:
                return profile
        raise ValueError('Select a serving profile qualified for this model.')

    @classmethod
    def from_entry(cls, entry: dict) -> 'RadianceModel':
        values = {key: entry[key] for key in cls.__dataclass_fields__ if key in entry}
        values.setdefault('filename', '')
        raw_files = values.get('files', ())
        if not isinstance(raw_files, (list, tuple)):
            raise ValueError('Invalid Radiance checkpoint file list.')
        files = []
        for item in raw_files:
            if isinstance(item, dict):
                item = (item.get('path'), item.get('size_bytes'))
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError('Invalid Radiance checkpoint file.')
            files.append((item[0], item[1]))
        values['files'] = tuple(files)
        raw_profiles = values.get('serving_profiles', ())
        if not isinstance(raw_profiles, (list, tuple)):
            raise ValueError('Invalid Radiance serving profile list.')
        profiles = tuple(RadianceServingProfile.from_entry(vars(item) if isinstance(item, RadianceServingProfile) else item)
                         for item in raw_profiles)
        if len({item.id for item in profiles}) != len(profiles) or any(item.id == 'default' for item in profiles):
            raise ValueError('Radiance serving profile IDs must be unique and cannot replace default.')
        values['serving_profiles'] = profiles
        toolbox_ids = values.get('toolbox_ids', ())
        if not isinstance(toolbox_ids, (list, tuple)) or any(
            not isinstance(item, str) or not re.fullmatch(r'[a-z0-9][a-z0-9-]*', item)
            for item in toolbox_ids
        ) or len(set(toolbox_ids)) != len(toolbox_ids):
            raise ValueError('Invalid compatible Radiance toolbox IDs.')
        values['toolbox_ids'] = tuple(toolbox_ids)
        platforms = values.get('platforms', ('r9700',))
        if not isinstance(platforms, (list, tuple)) or not platforms or any(
            not isinstance(item, str) or item not in {'r9700', 'strix-halo'} for item in platforms
        ) or len(set(platforms)) != len(platforms):
            raise ValueError('Invalid compatible Radiance platforms.')
        values['platforms'] = tuple(platforms)
        model = cls(**values)
        if not re.fullmatch(r'[0-9a-f]{40}', model.revision):
            raise ValueError('Radiance models require an immutable repository revision.')
        paths = [model.directory, *(path for path, _ in model.files)] if model.files else [model.directory, model.filename]
        for path in paths:
            if not isinstance(path, str) or not path or PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts or '\\' in path or path.startswith('-'):
                raise ValueError('Radiance model paths must be safe relative paths.')
        if model.files:
            names = [path for path, _ in model.files]
            if model.filename or len(set(names)) != len(names) or 'config.json' not in names \
                    or not any(name.endswith('.safetensors') for name in names):
                raise ValueError('Radiance checkpoints need config.json and safetensors weights.')
            if any(type(size) is not int or size <= 0 for _, size in model.files):
                raise ValueError('Radiance checkpoint files require exact positive sizes.')
            if model.size_bytes != sum(size for _, size in model.files):
                raise ValueError('Radiance checkpoint size must equal the sum of its files.')
        elif not model.filename.endswith('.rad') or len(PurePosixPath(model.filename).parts) != 1:
            raise ValueError('Select a compatible single-file .rad model container.')
        if type(model.size_bytes) is not int or model.size_bytes <= 0:
            raise ValueError('Radiance models require an exact positive file size.')
        if model.speculation not in {'mtp', 'dflash2', 'dspark', 'none'} or not valid_draft_tokens(model.draft_tokens):
            raise ValueError('Invalid bundled Radiance draft profile.')
        if model.task not in {'chat', 'embedding', 'rerank'}:
            raise ValueError('Invalid Radiance model task.')
        if model.task != 'chat' and (model.speculation != 'none' or model.vision or model.config_format != 'native-yaml'):
            raise ValueError('Radiance embedding and rerank models use native YAML without drafting or image input.')
        if model.files and model.config_format != 'native-yaml':
            raise ValueError('Radiance checkpoint directories need a native YAML Radiance model.')
        if isinstance(model.tensor_parallel, bool) or model.tensor_parallel not in {1, 2, 4}:
            raise ValueError('Invalid qualified Radiance GPU layout.')
        if model.ngram_placement not in {'auto', 'ram', 'disk'}:
            raise ValueError('Invalid qualified n-gram placement.')
        if type(model.max_sessions) is not int or not 1 <= model.max_sessions <= 16:
            raise ValueError('Invalid qualified Radiance concurrency limit.')
        if type(model.context_size) is not int or model.context_size < 1:
            raise ValueError('Default context must be a positive integer.')
        if model.default_profile != 'default' and model.default_profile not in {item.id for item in profiles}:
            raise ValueError('Select an existing default Radiance serving profile.')
        if model.config_format not in {'cli', 'yaml', 'native-yaml'}:
            raise ValueError('Invalid Radiance configuration format.')
        if model.config_format != 'native-yaml' and any(
            getattr(profile, field) is not None for profile in profiles
            for field in ('gpu_headroom_mib', 'load_timeout_s', 'vision_tower_placement')
        ):
            raise ValueError('GPU headroom, load timeout and vision placement need a native YAML Radiance model.')
        if model.served_model_name is not None and (
            not isinstance(model.served_model_name, str)
            or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', model.served_model_name)
        ):
            raise ValueError('Invalid Radiance served model name.')
        if model.kv_cache_dtype not in {'fp8', 'i8', 'bf16'}:
            raise ValueError('Invalid Radiance KV cache type.')
        if model.thinking_effort not in {'auto', 'none', 'low', 'medium', 'high', 'xhigh'}:
            raise ValueError('Invalid Radiance thinking effort.')
        return model


def get_models_dir() -> Path:
    default = load_model_catalog().backends['radiance'].storage['default']
    return Path(get_backend_settings('radiance').get('models_dir', default)).expanduser().resolve()


def save_models_dir(value: str) -> bool:
    if not value.strip():
        return False
    try:
        path = Path(value).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError):
        return False
    return save_backend_settings('radiance', {'models_dir': str(path)})


def load_models() -> tuple[RadianceModel, ...]:
    return tuple(RadianceModel.from_entry(entry) for entry in load_model_catalog().backends['radiance'].entries)


def get_model(model_id: str) -> RadianceModel:
    for model in load_models():
        if model.id == model_id:
            return model
    raise ValueError('Select a curated Radiance model.')


def missing_files(model: RadianceModel, directory: Path | None = None) -> list[tuple[str, int]]:
    """Return the (path, size) entries that are absent or incomplete locally."""
    if not model.is_checkpoint:
        return [] if resolved_path(model, directory) else [(model.filename, model.size_bytes)]
    root = (directory if directory is not None else get_models_dir()) / model.directory
    missing = []
    for path, size in model.files:
        try:
            complete = (root / path).is_file() and (root / path).stat().st_size == size
        except OSError:
            complete = False
        if not complete:
            missing.append((path, size))
    return missing


def resolved_path(model: RadianceModel, directory: Path | None = None) -> Path | None:
    root = directory if directory is not None else get_models_dir()
    if model.is_checkpoint:
        return None if missing_files(model, root) else (root / model.directory).resolve()
    for candidate in (root / model.directory / model.filename, root / model.filename):
        try:
            if candidate.is_file() and candidate.stat().st_size == model.size_bytes:
                return candidate.resolve()
        except OSError:
            continue
    return None


def model_status(model: RadianceModel, directory: Path | None = None) -> str:
    return 'Ready' if resolved_path(model, directory) else 'Missing / incomplete'


def download_command(model: RadianceModel, directory: Path) -> list[str]:
    sibling = Path(sys.executable).with_name('hf')
    hf = str(sibling) if sibling.is_file() else (shutil.which('hf') or 'hf')
    names = [path for path, _ in getattr(model, 'files', ())] or [model.filename]
    return huggingface_download_command([hf, 'download', model.repo, *names, '--revision', model.revision,
            '--local-dir', str(directory.expanduser().resolve() / model.directory)])
