"""Radiance server controls and reviewed launch preview."""
import os
import shlex
import shutil
import subprocess
from pathlib import Path

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Input, Label, Static

from ai_toolbox_cockpit.backends.base import BackendServerPanel
from ai_toolbox_cockpit.runtime.engines import detect_container_engines
from ai_toolbox_cockpit.runtime.server_process import run_foreground_server
from ai_toolbox_cockpit.runtime.terminal import pause_after_failure
from ai_toolbox_cockpit.settings import config_path, get_backend_settings, save_backend_settings
from ai_toolbox_cockpit.widgets import ConfirmModal, SearchableSelect
from .fleet import load_fleets
from .model_manager import get_model, get_models_dir, load_models, model_status, resolved_path, save_models_dir
from .server_runner import (API_KEY_ENV, CONTAINER_NAME, SERVICE_CONTAINER, SERVICE_NAME, build_fleet_launch,
                            build_server_launch, build_user_service)

SINGLE_MODEL_ROWS = ('#radiance-model-row', '#radiance-profile-row', '#radiance-profile-summary',
                     '#radiance-speculation-row', '#radiance-draft-row', '#radiance-draft-help',
                     '#radiance-thinking-row', '#radiance-vision-row', '#radiance-tp-row',
                     '#radiance-context-row', '#radiance-scaling-row', '#radiance-sessions-row')


def radiance_config_file() -> Path:
    return config_path().parent / 'radiance' / 'radiance.yaml'


def service_config_file() -> Path:
    return config_path().parent / 'radiance' / 'service.yaml'


def service_env_file() -> Path:
    return config_path().parent / 'radiance' / 'service.env'


def service_unit_file() -> Path:
    return config_path().parent.parent / 'systemd' / 'user' / SERVICE_NAME


def _gpus(member) -> str:
    if member.cards:
        return ('GPU ' if len(member.cards) == 1 else 'GPUs ') + ' + '.join(str(card) for card in member.cards)
    return f'{member.tensor_parallel} GPUs' if member.tensor_parallel > 1 else '1 GPU'


class RadianceServerPanel(BackendServerPanel):
    backend_label = 'Radiance'
    DEFAULT_CSS = '''
    RadianceServerPanel .inline-row .inline-label { width: 23; }
    #radiance-draft-tokens { width: 10; }
    #radiance-draft-tokens:disabled { color: #8f969e; background: #171a1d; }
    #radiance-draft-tokens-label.-disabled { color: #8f969e; }
    #radiance-draft-help { height: auto; margin: 0 1 1 25; }
    '''

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.platform_id = ''
        self._pending_command = []
        self._pending_settings = {}
        self._context_profile = None
        self._context_values = {}
        self._scaling_values = {}
        self._session_values = {}
        self._draft_model = None
        self._draft_values = {}
        self._speculation_choice = None
        self._pending_config = None
        self._pending_service = None
        self._fleet_inputs = {}
        self._platform_models = {}

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Label(self.backend_label, classes='panel-title')
            yield Static('Download models in Models. '
                         'Ctrl+C stops the server and returns here.', classes='panel-copy')
            for key, label in [('engine', 'Container engine'), ('layout', 'Served models'),
                               ('image', 'Toolbox image'),
                               ('model', 'Native model'), ('profile', 'Serving profile'),
                               ('speculation', 'Speculative decoding'),
                               ('thinking', 'Thinking effort'), ('vision', 'Image input'),
                               ('apikey', 'API key')]:
                with Horizontal(classes='inline-row', id=f'radiance-{key}-row'):
                    yield Label(label, classes='inline-label', id=f'radiance-{key}-label')
                    yield SearchableSelect(f'Select {label.lower()}', id=f'radiance-{key}')
                if key == 'layout':
                    yield Static('', id='radiance-fleet-summary', classes='panel-copy')
                    for fleet_index, fleet in enumerate(load_fleets()):
                        for member_index, member in enumerate(fleet.members):
                            suffix = f'{fleet_index}-{member_index}'
                            self._fleet_inputs.setdefault(fleet.id, []).append((member, suffix))
                            with Horizontal(classes='inline-row fleet-context-row', id=f'radiance-fleet-context-row-{suffix}'):
                                yield Label(member.label or 'Context tokens', classes='inline-label',
                                            id=f'radiance-fleet-context-{suffix}-label')
                                yield Input(str(member.context_size or ''), id=f'radiance-fleet-context-{suffix}')
                            if member.sessions_label:
                                with Horizontal(classes='inline-row fleet-context-row', id=f'radiance-fleet-sessions-row-{suffix}'):
                                    yield Label(member.sessions_label, classes='inline-label',
                                                id=f'radiance-fleet-sessions-{suffix}-label')
                                    yield Input(str(member.sessions or 1), id=f'radiance-fleet-sessions-{suffix}')
                if key == 'speculation':
                    with Horizontal(classes='inline-row', id='radiance-draft-row'):
                        yield Label('Draft tokens', classes='inline-label', id='radiance-draft-tokens-label')
                        yield Input('3', id='radiance-draft-tokens')
                        yield Button('Model default', id='radiance-draft-default')
                    yield Static('', id='radiance-draft-help')
                if key == 'profile':
                    yield Static('', id='radiance-profile-summary', classes='panel-copy')
            for key, label, value in [('directory', 'Models directory', str(get_models_dir())),
                                      ('host', 'Bind address', '127.0.0.1'), ('port', 'API port', '18890'),
                                      ('tp', 'GPU count', '2'), ('context', 'Context tokens', ''),
                                      ('scaling', 'Context scaling', 'none'),
                                      ('sessions', 'Concurrent requests', '1')]:
                with Horizontal(classes='inline-row', id=f'radiance-{key}-row'):
                    yield Label(label, classes='inline-label', id=f'radiance-{key}-label')
                    yield Input(value=value, id=f'radiance-{key}', disabled=key in {'tp', 'sessions'})
                    if key in {'context', 'scaling'}:
                        yield Button('Profile default', id=f'radiance-{key}-default')
            with Horizontal(classes='inline-row'):
                yield Button('Save Path', id='radiance-server-save-path')
                yield Button('Scan Local', id='radiance-server-scan')
            with Horizontal(classes='inline-row'):
                yield Button('Start Radiance', id='radiance-start', variant='primary')
                yield Button('Install user service', id='radiance-install-service')

    def on_mount(self):
        # App CSS overrides DEFAULT_CSS; these dimensions define the panel layout.
        for row in self.query('.fleet-context-row'):
            row.display = False
        for label in self.query('.inline-label'):
            label.styles.width = 23
        self.query_one('#radiance-draft-tokens', Input).styles.width = 10
        self.query_one('#radiance-draft-help').styles.margin = (0, 1, 1, 25)
        saved = get_backend_settings('radiance')
        engines = [(item.value, item.value) for item in detect_container_engines()]
        control = self.query_one('#radiance-engine', SearchableSelect)
        control.set_options(engines)
        control.value = saved.get('engine') if saved.get('engine') in dict(engines) else (engines[0][1] if engines else '')
        for key, options, default in [
            ('thinking', [('Model default', 'auto'), ('Disabled', 'none'), ('Low', 'low'), ('Medium', 'medium'), ('High', 'high'), ('Extra high', 'xhigh')], 'auto'),
            ('vision', [('Enabled', 'enabled'), ('Disabled', 'disabled')], 'enabled'),
            ('apikey', [('Not required', 'off'), (f'From {API_KEY_ENV}', 'env')],
             'env' if os.environ.get(API_KEY_ENV) else 'off')]:
            control = self.query_one(f'#radiance-{key}', SearchableSelect)
            control.set_options(options)
            control.value = saved.get(key, default)
        for key in ('host', 'port', 'tp', 'context', 'scaling', 'sessions'):
            if key in saved:
                self.query_one(f'#radiance-{key}', Input).value = str(saved[key])
        self.platform_id = self.app.active_platform_id
        self._refresh_layouts(saved.get('layout'))
        for key, prefix in (('fleet_context', 'context'), ('fleet_sessions', 'sessions')):
            saved_values = saved.get(key, {})
            for fleet_id, rows in self._fleet_inputs.items():
                values = saved_values.get(fleet_id, {}) if isinstance(saved_values, dict) else {}
                for member, suffix in rows:
                    fields = self.query(f'#radiance-fleet-{prefix}-{suffix}')
                    if fields and isinstance(values, dict) and member.model_id in values:
                        fields.first(Input).value = str(values[member.model_id])
        self.set_platform(self.app.active_platform_id)
        self.refresh_model_inventory()
        self._sync_layout()

    def _platform_fleets(self):
        return [fleet for fleet in load_fleets()
                if all(self.platform_id in model.platforms for _, model in fleet.models())]

    def _refresh_layouts(self, preferred=None):
        layout = self.query_one('#radiance-layout', SearchableSelect)
        fleets = self._platform_fleets()
        current = preferred if preferred is not None else layout.value
        layout.set_options([('Single model', 'single'), *((fleet.name, fleet.id) for fleet in fleets)])
        layout.value = current if current in {fleet.id for fleet in fleets} else 'single'

    def _selected_image(self):
        toolboxes = getattr(self.app.toolbox_catalog, 'toolboxes', {})
        return toolboxes.get(self.query_one('#radiance-image', SearchableSelect).value)

    def _native_launch(self, model, image=None) -> bool:
        """Whether this model starts from a mounted native configuration on the selected image."""
        image = image if image is not None else self._selected_image()
        shell = image.toolbox_compatible if image is not None else True
        return model.config_format == 'native-yaml' or (model.config_format == 'yaml' and not shell)

    def _selected_fleet(self):
        value = self.query_one('#radiance-layout', SearchableSelect).value
        return next((fleet for fleet in self._platform_fleets() if fleet.id == value), None)

    def _sync_layout(self):
        fleet = self._selected_fleet()
        for selector in SINGLE_MODEL_ROWS:
            self.query_one(selector).display = fleet is None
        summary = self.query_one('#radiance-fleet-summary', Static)
        summary.display = fleet is not None
        for fleet_id, rows in self._fleet_inputs.items():
            for _, suffix in rows:
                for row in self.query(f'#radiance-fleet-context-row-{suffix}, #radiance-fleet-sessions-row-{suffix}'):
                    row.display = fleet is not None and fleet.id == fleet_id
        model_id = self.query_one('#radiance-model', SearchableSelect).value
        if fleet is not None:
            root = get_models_dir()
            lines = [fleet.description]
            for member, model in fleet.models():
                loading = 'always loaded' if member.pin else f'loads on request, unloads after {member.idle_unload} idle'
                lines.append(f'• {model.config_name}: {model.name}, {_gpus(member)}, {loading} '
                             f'— {model_status(model, root)}')
            summary.update('\n'.join(lines))
            self.query_one('#radiance-apikey-row').display = True
        elif model_id:
            model = get_model(model_id)
            self.query_one('#radiance-scaling-row').display = model.config_format == 'yaml'
            self.query_one('#radiance-apikey-row').display = self._native_launch(model)
            profile_summary = self.query_one('#radiance-profile-summary', Static)
            profile_summary.display = bool(str(profile_summary.render()).strip())

    @on(SearchableSelect.Changed, '#radiance-image')
    def image_changed(self):
        if self.is_mounted:
            self._sync_layout()

    @on(SearchableSelect.Changed, '#radiance-layout')
    def layout_changed(self):
        if not self.is_mounted:
            return
        model_id = self.query_one('#radiance-model', SearchableSelect).value
        self._refresh_images(get_model(model_id) if model_id else None)
        self._sync_layout()

    def set_platform(self, platform_id):
        if self.is_mounted and self.platform_id:
            self._platform_models[self.platform_id] = self.query_one('#radiance-model', SearchableSelect).value
        self.platform_id = platform_id
        if not self.is_mounted:
            return
        self.refresh_model_inventory()

    def _refresh_images(self, model=None):
        fleet = self._selected_fleet()
        allowed = fleet.toolbox_ids if fleet is not None else (model.toolbox_ids if model is not None else ())
        items = [item for item in self.app.toolbox_catalog.platform_toolboxes(self.platform_id)
                 if item.backend == 'radiance' and (not allowed or item.id in allowed)]
        select = self.query_one('#radiance-image', SearchableSelect)
        previous = select.value or get_backend_settings('radiance').get('image', '')
        select.set_options([(item.name, item.id) for item in items])
        select.value = previous if previous in {item.id for item in items} else (items[0].id if items else '')
        self.query_one('#radiance-start', Button).disabled = not items

    def refresh_model_inventory(self):
        root = get_models_dir()
        self.query_one('#radiance-directory', Input).value = str(root)
        select = self.query_one('#radiance-model', SearchableSelect)
        models = [model for model in load_models() if self.platform_id in model.platforms]
        ids = {model.id for model in models}
        previous = select.value if select.value in ids else self._platform_models.get(
            self.platform_id, get_backend_settings('radiance').get('model', ''))
        select.set_options([(f'{model.name} — {model_status(model, root)}', model.id) for model in models])
        select.value = previous if previous in ids else (models[0].id if models else '')
        self._refresh_layouts()
        self._refresh_images(get_model(select.value) if select.value else None)
        self._sync_layout()

    @on(SearchableSelect.Changed, '#radiance-model')
    def model_changed(self):
        if not self.is_mounted:
            return
        value = self.query_one('#radiance-model', SearchableSelect).value
        if not value:
            return
        model = get_model(value)
        self._refresh_images(model)
        saved = get_backend_settings('radiance')
        field = self.query_one('#radiance-draft-tokens', Input)
        if self._draft_model != value:
            if self._draft_model is not None:
                self._draft_values[self._draft_model] = field.value
            depth = self._draft_values.get(value, model.draft_tokens)
            if self._draft_model is None and saved.get('model') == value:
                depth = saved.get('draft_tokens', depth)
            field.value = str(depth)
            self._draft_model = value
        decoding = self.query_one('#radiance-speculation', SearchableSelect)
        choice = self._speculation_choice or saved.get('speculation', 'bundled')
        labels = {'mtp': 'MTP', 'dflash2': 'DFlash2', 'dspark': 'DSpark'}
        decoding.set_options([('Disabled', 'baseline')] + ([(labels[model.speculation], 'bundled')]
                                                           if model.speculation in labels else []))
        decoding.value = 'baseline' if model.speculation not in labels else (
            choice if choice in {'baseline', 'bundled'} else 'bundled')
        decoding.disabled = model.speculation not in labels
        thinking = self.query_one('#radiance-thinking', SearchableSelect)
        thinking.disabled = model.task != 'chat'
        self.speculation_changed()
        vision = self.query_one('#radiance-vision', SearchableSelect)
        previous_vision = vision.value or saved.get('vision', 'enabled')
        if getattr(self, '_vision_control_model', None) != model.id:
            if model.vision and saved.get('vision_model_id') == model.id:
                previous_vision = saved.get('vision', 'enabled')
            elif model.family == 'qwen4' and model.vision:
                previous_vision = 'enabled'
            self._vision_control_model = model.id
        vision.set_options(([('Enabled', 'enabled')] if model.vision else []) + [('Disabled', 'disabled')])
        vision.value = previous_vision if model.vision else 'disabled'
        vision.disabled = not model.vision
        select = self.query_one('#radiance-profile', SearchableSelect)
        previous = select.value or get_backend_settings('radiance').get('profile', 'default')
        profiles = model.available_profiles()
        select.set_options([(profile.name, profile.id) for profile in profiles])
        select.value = previous if previous in {profile.id for profile in profiles} else model.default_profile
        self.profile_changed()

    @on(SearchableSelect.Changed, '#radiance-speculation')
    def speculation_changed(self):
        if not self.is_mounted:
            return
        choice = self.query_one('#radiance-speculation', SearchableSelect).value
        if choice not in {'baseline', 'bundled'}:
            return
        if not self.query_one('#radiance-speculation', SearchableSelect).disabled:
            self._speculation_choice = choice
        self.query_one('#radiance-draft-tokens', Input).disabled = choice == 'baseline'
        self.query_one('#radiance-draft-default', Button).disabled = choice == 'baseline'
        self.query_one('#radiance-draft-tokens-label').set_class(choice == 'baseline', '-disabled')
        model = get_model(self.query_one('#radiance-model', SearchableSelect).value)
        allowed = '1–16 or auto' if model.draft_tokens == 'auto' else '1–16'
        self.query_one('#radiance-draft-help', Static).update('Speculative decoding is disabled.' if choice == 'baseline'
            else f'Tokens proposed per step ({allowed}). Model default: {model.draft_tokens}.')

    @on(Button.Pressed, '#radiance-draft-default')
    def reset_draft_tokens(self):
        model_id = self.query_one('#radiance-model', SearchableSelect).value
        if model_id:
            self.query_one('#radiance-draft-tokens', Input).value = str(get_model(model_id).draft_tokens)

    @on(SearchableSelect.Changed, '#radiance-profile')
    def profile_changed(self):
        if not self.is_mounted:
            return
        model_id = self.query_one('#radiance-model', SearchableSelect).value
        profile_id = self.query_one('#radiance-profile', SearchableSelect).value
        if not model_id or not profile_id:
            return
        model = get_model(model_id)
        profile = model.serving_profile(profile_id)
        identity = (model_id, profile_id)
        if identity != self._context_profile:
            saved = get_backend_settings('radiance')
            saved_profile = saved.get('profile', 'default')
            if saved_profile == 'default':
                saved_profile = model.default_profile
            defaults = {
                'context': profile.context_size or model.context_size,
                'scaling': profile.rope_scaling or 'none',
                'sessions': profile.default_sessions,
            }
            stores = {'context': self._context_values, 'scaling': self._scaling_values,
                      'sessions': self._session_values}
            for key, default in defaults.items():
                field = self.query_one(f'#radiance-{key}', Input)
                if self._context_profile is not None:
                    stores[key][self._context_profile] = field.value
                value = stores[key].get(identity, default)
                if (self._context_profile is None and saved.get('model') == model_id
                        and saved_profile == profile_id):
                    value = saved.get(key, value)
                field.value = str(value)
            self._context_profile = identity
        self.query_one('#radiance-tp', Input).value = str(profile.tensor_parallel)
        self.query_one('#radiance-sessions', Input).disabled = profile.max_sessions == 1
        summary = self.query_one('#radiance-profile-summary', Static)
        summary.update(profile.description)
        self._sync_layout()

    @on(Button.Pressed, '#radiance-context-default')
    def reset_context(self):
        model_id = self.query_one('#radiance-model', SearchableSelect).value
        if model_id:
            model = get_model(model_id)
            profile = model.serving_profile(self.query_one('#radiance-profile', SearchableSelect).value)
            self.query_one('#radiance-context', Input).value = str(profile.context_size or model.context_size)

    @on(Button.Pressed, '#radiance-scaling-default')
    def reset_scaling(self):
        model_id = self.query_one('#radiance-model', SearchableSelect).value
        if model_id:
            model = get_model(model_id)
            profile = model.serving_profile(self.query_one('#radiance-profile', SearchableSelect).value)
            self.query_one('#radiance-scaling', Input).value = profile.rope_scaling or 'none'

    @on(Button.Pressed, '#radiance-server-save-path')
    def save_path(self):
        if save_models_dir(self.query_one('#radiance-directory', Input).value):
            self.refresh_model_inventory()
            self.app.query_one('#model-panel-radiance').refresh_inventory()
        else:
            self.notify('Could not create or save that directory.', severity='error')

    @on(Button.Pressed, '#radiance-server-scan')
    def scan(self):
        self.refresh_model_inventory()

    def _api_key_env(self, choice: str) -> str | None:
        if choice != 'env':
            return None
        if not os.environ.get(API_KEY_ENV):
            raise ValueError(f'Set {API_KEY_ENV} before starting Cockpit, or set API key to Not required.')
        return API_KEY_ENV

    def _build_launch(self, config_file: Path, container_name: str):
        image_id = self.query_one('#radiance-image', SearchableSelect).value
        image = self.app.toolbox_catalog.toolboxes.get(image_id)
        if not image or image.backend != 'radiance' or image_id not in self.app.toolbox_catalog.platform(self.platform_id).toolbox_ids:
            raise ValueError('Select a Radiance image for this platform.')
        engine_args = list(self.app.toolbox_catalog.runtime_profiles[image.runtime_profile].engine_args)
        fleet = self._selected_fleet()
        if fleet is not None:
            return self._fleet_launch(fleet, image, engine_args, config_file, container_name)
        return self._single_launch(image, engine_args, config_file, container_name)

    @on(Button.Pressed, '#radiance-start')
    def start(self):
        try:
            launch = self._build_launch(radiance_config_file(), CONTAINER_NAME)
        except (ValueError, OSError) as error:
            self.notify(str(error), severity='error')
            return
        self._pending_command = launch.command
        self._pending_config = launch.config
        message = 'Start Radiance?\n\n'
        if launch.config:
            message += f'Configuration written to {radiance_config_file()}:\n\n{launch.config}\n'
        self.app.push_screen(ConfirmModal(message + shlex.join(launch.command),
                                         yes_text='Start', copy_text=shlex.join(launch.command)), self._confirmed)

    def _fleet_launch(self, fleet, image, engine_args, config_file, container_name):
        values = {key: self.query_one(f'#radiance-{key}', Input).value.strip() for key in ('directory', 'host', 'port')}
        if not values['directory']:
            raise ValueError('Enter a model directory.')
        selections = {key: self.query_one(f'#radiance-{key}', SearchableSelect).value
                      for key in ('engine', 'image', 'layout', 'apikey')}
        if image.id not in fleet.toolbox_ids:
            raise ValueError('Select a matching Radiance toolbox for this fleet.')
        contexts, requests = {}, {}
        for member, suffix in self._fleet_inputs.get(fleet.id, []):
            try:
                contexts[member.model_id] = int(self.query_one(f'#radiance-fleet-context-{suffix}', Input).value.strip())
            except ValueError:
                raise ValueError('Context must be a positive integer.') from None
            fields = self.query(f'#radiance-fleet-sessions-{suffix}')
            if fields:
                try:
                    requests[member.model_id] = int(fields.first(Input).value.strip())
                except ValueError:
                    raise ValueError('Concurrent requests must be a positive integer.') from None
        root = Path(values['directory']).expanduser().resolve()
        models, paths = {}, {}
        for member, model in fleet.models():
            path = resolved_path(model, root)
            if path is None:
                raise ValueError(f'Download or repair {model.name} in Models.')
            models[model.id], paths[model.id] = model, path
        launch = build_fleet_launch(
            engine=selections['engine'], image=image.image, engine_args=engine_args, platform_id=self.platform_id,
            fleet=fleet, models=models, model_paths=paths, config_file=config_file,
            host=values['host'], port=int(values['port']), api_key_env=self._api_key_env(selections['apikey']),
            context_sizes=contexts, sessions=requests, container_name=container_name)
        saved = get_backend_settings('radiance')
        stored = {}
        for key, entered in (('fleet_context', contexts), ('fleet_sessions', requests)):
            previous = saved.get(key, {})
            stored[key] = {**(previous if isinstance(previous, dict) else {}), fleet.id: entered}
        self._pending_settings = {**values, **selections, 'models_dir': str(root), **stored}
        return launch

    def _single_launch(self, image, engine_args, config_file, container_name):
        values = {key: self.query_one(f'#radiance-{key}', Input).value.strip()
                  for key in ('directory', 'host', 'port', 'tp', 'context', 'scaling', 'sessions')}
        if not values['directory']:
            raise ValueError('Enter a model directory.')
        selections = {key: self.query_one(f'#radiance-{key}', SearchableSelect).value
                      for key in ('engine', 'image', 'layout', 'model', 'profile', 'speculation', 'thinking', 'vision', 'apikey')}
        model = get_model(selections['model'])
        draft_tokens = None
        if selections['speculation'] == 'bundled' and model.speculation != 'none':
            entered = self.query_one('#radiance-draft-tokens', Input).value.strip()
            if model.draft_tokens == 'auto' and entered.lower() == 'auto':
                draft_tokens = 'auto'
            else:
                try:
                    draft_tokens = int(entered)
                except ValueError:
                    raise ValueError('Draft tokens must be auto or an integer between 1 and 16.'
                                     if model.draft_tokens == 'auto' else
                                     'Draft tokens must be an integer between 1 and 16.') from None
        api_key_env = self._api_key_env(selections['apikey']) if self._native_launch(model, image) else None
        if model.toolbox_ids and image.id not in model.toolbox_ids:
            raise ValueError('Select a matching Radiance toolbox for this model.')
        path = resolved_path(model, Path(values['directory']).expanduser().resolve())
        if path is None:
            raise ValueError('Download or repair the selected native model in Models.')
        launch = build_server_launch(
            engine=selections['engine'], image=image.image, platform_id=self.platform_id,
            engine_args=engine_args,
            model=model, model_path=path, host=values['host'], port=int(values['port']),
            tensor_parallel=int(values['tp']), serving_profile=selections['profile'],
            context_size=int(values['context']), sessions=int(values['sessions']),
            rope_scaling=values['scaling'] if model.config_format == 'yaml' else None,
            speculation=model.speculation if selections['speculation'] == 'bundled' and model.speculation != 'none' else 'baseline',
            draft_tokens=draft_tokens,
            vision_enabled=selections['vision'] == 'enabled',
            thinking_effort=selections['thinking'] if model.task == 'chat' else 'auto',
            api_key_env=api_key_env, config_file=config_file, container_name=container_name,
            shell_available=image.toolbox_compatible)
        self._pending_settings = {**values, **selections, 'vision_model_id': model.id,
                                  'draft_tokens': self.query_one('#radiance-draft-tokens', Input).value,
                                  'models_dir': str(Path(values['directory']).expanduser().resolve())}
        return launch

    def _confirmed(self, confirmed):
        if not confirmed:
            return
        if self._pending_config is not None:
            target = radiance_config_file()
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(self._pending_config, encoding='utf-8')
            except OSError as error:
                self.notify(f'Could not write {target}: {error}', severity='error')
                return
        save_backend_settings('radiance', self._pending_settings)
        with self.app.suspend():
            run_foreground_server(self._pending_command, self._pending_command[0], CONTAINER_NAME)

    @on(Button.Pressed, '#radiance-install-service')
    def install_service(self):
        try:
            launch = self._build_launch(service_config_file(), SERVICE_CONTAINER)
            engine = launch.command[0]
            engine_path = shutil.which(engine) or f'/usr/bin/{engine}'
            uses_key = API_KEY_ENV in launch.command
            unit = build_user_service(launch.command, engine_path=engine_path,
                                      env_file=service_env_file() if uses_key else None)
        except (ValueError, OSError) as error:
            self.notify(str(error), severity='error')
            return
        self._pending_service = (launch, unit, uses_key)
        files = [str(service_unit_file())]
        if launch.config is not None:
            files.append(str(service_config_file()))
        if uses_key:
            files.append(f'{service_env_file()} ({API_KEY_ENV}, readable only by you)')
        message = ('Install and start the Radiance user service?\n\nWrites:\n' + '\n'.join(f'  {item}' for item in files)
                   + f'\n\nThen runs systemctl --user daemon-reload, enable {SERVICE_NAME} and restart it. '
                   'To start it at boot before you log in, also run: loginctl enable-linger\n\n')
        if launch.config:
            message += f'{launch.config}\n'
        self.app.push_screen(ConfirmModal(message + unit, yes_text='Install', copy_text=unit),
                             self._service_confirmed)

    def _service_confirmed(self, confirmed):
        if not confirmed:
            return
        launch, unit, uses_key = self._pending_service
        try:
            if launch.config is not None:
                service_config_file().parent.mkdir(parents=True, exist_ok=True)
                service_config_file().write_text(launch.config, encoding='utf-8')
            if uses_key:
                key = os.environ.get(API_KEY_ENV, '')
                if not key or '\n' in key:
                    raise ValueError(f'Set {API_KEY_ENV} before starting Cockpit, or set API key to Not required.')
                service_env_file().parent.mkdir(parents=True, exist_ok=True)
                descriptor = os.open(service_env_file(), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
                    stream.write(f'{API_KEY_ENV}={key}\n')
                os.chmod(service_env_file(), 0o600)
            service_unit_file().parent.mkdir(parents=True, exist_ok=True)
            service_unit_file().write_text(unit, encoding='utf-8')
        except (ValueError, OSError) as error:
            self.notify(str(error), severity='error')
            return
        save_backend_settings('radiance', self._pending_settings)
        failed = None
        with self.app.suspend():
            for command in (['systemctl', '--user', 'daemon-reload'],
                            ['systemctl', '--user', 'enable', SERVICE_NAME],
                            ['systemctl', '--user', 'restart', SERVICE_NAME]):
                try:
                    subprocess.run(command, check=True)
                except (OSError, subprocess.SubprocessError) as error:
                    failed = f'{shlex.join(command)} failed: {error}'
                    pause_after_failure(failed)
                    break
        if failed:
            self.notify('The service files are written; systemctl could not start the service.', severity='error')
        else:
            self.notify(f'Radiance user service started. Logs: journalctl --user -u {SERVICE_NAME} -f')

