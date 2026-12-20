"""Saved settings and model changes must preserve explicit speculation choices."""
import asyncio
from unittest.mock import patch
import pytest
from textual.app import App
from textual.widgets import Input
from ai_toolbox_cockpit.catalog import load_toolbox_catalog
from ai_toolbox_cockpit.backends.radiance.server import RadianceServerPanel
from ai_toolbox_cockpit.backends.radiance.model_manager import load_models
from ai_toolbox_cockpit.settings import save_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect


@pytest.mark.parametrize("saved_choice,choice", [("baseline","baseline"), ("bundled","bundled"), ("invalid","bundled")])
def test_saved_decoding_and_depth_survive_reopen_refresh_and_model_switch(saved_choice, choice):
    models = load_models()
    flash = next(model for model in models if model.speculation == "mtp")
    from dataclasses import replace
    other = replace(flash, id="dflash-test-fixture", name="DFlash test fixture", speculation="dflash2", draft_tokens=7)
    fixtures = (flash, other)
    save_backend_settings("radiance", {"model": flash.id, "speculation": saved_choice, "draft_tokens": "5"})
    class TestApp(App):
        active_platform_id = "r9700"
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield RadianceServerPanel(id="panel")
    async def check():
        with patch("ai_toolbox_cockpit.backends.radiance.server.detect_container_engines", return_value=[]), patch("ai_toolbox_cockpit.backends.radiance.server.load_models", return_value=fixtures), patch("ai_toolbox_cockpit.backends.radiance.server.get_model", side_effect=lambda key: next(model for model in fixtures if model.id == key)):
            for _ in range(2):
                app = TestApp()
                async with app.run_test(size=(120, 40)) as pilot:
                    await pilot.pause()
                    select = app.query_one("#radiance-model", SearchableSelect)
                    mode = app.query_one("#radiance-speculation", SearchableSelect)
                    depth = app.query_one("#radiance-draft-tokens", Input)
                    assert select.value == flash.id
                    assert mode.value == choice
                    assert depth.value == "5"
                    assert depth.disabled == (choice == "baseline")
                    app.query_one("#panel").refresh_model_inventory()
                    await pilot.pause()
                    assert depth.value == "5"
                    select.value = other.id
                    await pilot.pause()
                    assert depth.value == "7"
                    assert mode.value == choice
                    select.value = flash.id
                    await pilot.pause()
                    assert depth.value == "5"
                    assert mode.value == choice
    asyncio.run(check())


@pytest.mark.parametrize('saved', [False, True])
def test_21_profile_defaults_and_explicit_overrides_survive_switch_and_refresh(saved):
    from ai_toolbox_cockpit.backends.radiance.model_manager import RadianceModel
    original = next(item for item in load_models() if item.speculation == 'mtp')
    model = RadianceModel.from_entry(dict(vars(original), id='iqrv4-ui-fixture',
        config_format='yaml', kv_cache_dtype='i8', context_size=262144, default_profile='single-1m',
        serving_profiles=[dict(id='single-1m', name='Single user · 1M', tensor_parallel=4,
            context_size=1000000, rope_scaling='yarn:4:262144'),
            dict(id='ram', name='RAM n-grams', tensor_parallel=4, max_sessions=16,
                 default_sessions=1, context_size=262144)]))
    if saved:
        save_backend_settings('radiance', {'model': model.id, 'profile': 'single-1m',
            'context': '2000001', 'scaling': 'yarn:8:262144', 'sessions': '1'})
    class TestApp(App):
        active_platform_id = 'r9700'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield RadianceServerPanel(id='panel')
    async def check():
        module = 'ai_toolbox_cockpit.backends.radiance.server'
        with patch(module + '.detect_container_engines', return_value=[]), \
             patch(module + '.load_models', return_value=(model,)), \
             patch(module + '.get_model', return_value=model):
            for _ in range(2):
                app = TestApp()
                async with app.run_test(size=(140, 48)) as pilot:
                    await pilot.pause()
                    panel = app.query_one('#panel')
                    profile = app.query_one('#radiance-profile', SearchableSelect)
                    assert profile.value == 'single-1m'
                    await pilot.pause()
                    context = app.query_one('#radiance-context', Input)
                    scaling = app.query_one('#radiance-scaling', Input)
                    sessions = app.query_one('#radiance-sessions', Input)
                    assert context.value == ('2000001' if saved else '1000000')
                    assert scaling.value == ('yarn:8:262144' if saved else 'yarn:4:262144')
                    assert scaling.display
                    assert sessions.value == '1'
                    context.value = '3000001'
                    scaling.value = 'yarn:12:262144'
                    profile.value = 'ram'
                    await pilot.pause()
                    assert (context.value, scaling.value, sessions.value) == ('262144', 'none', '1')
                    sessions.value = '8'
                    panel.refresh_model_inventory()
                    await pilot.pause()
                    assert sessions.value == '8'
                    profile.value = 'single-1m'
                    await pilot.pause()
                    assert (context.value, scaling.value) == ('3000001', 'yarn:12:262144')
                    panel.reset_context()
                    assert context.value == '1000000'
                    assert scaling.value == 'yarn:12:262144'
                    panel.reset_scaling()
                    assert scaling.value == 'yarn:4:262144'
                    profile.value = 'ram'
                    await pilot.pause()
                    assert sessions.value == '8'
                    app.save_screenshot('/tmp/radiance21-profile-controls.svg')
    asyncio.run(check())



def test_version_selection_follows_model_and_missing_matching_image_disables_start():
    from dataclasses import replace
    from types import SimpleNamespace
    from textual.widgets import Button
    old = replace(load_models()[0], toolbox_ids=('radiance-legacy',))
    new = replace(old, id='iqrv4-version-fixture', config_format='yaml',
                  kv_cache_dtype='i8', toolbox_ids=('radiance-21',))
    models = {old.id: old, new.id: new}
    images = [SimpleNamespace(id='radiance-legacy', name='Radiance 1.12', backend='radiance'),
              SimpleNamespace(id='radiance-21', name='Radiance 2.1', backend='radiance')]
    save_backend_settings('radiance', {'model': old.id, 'image': 'radiance-legacy'})
    class TestApp(App):
        active_platform_id = 'r9700'
        toolbox_catalog = SimpleNamespace(platform_toolboxes=lambda _: images)
        def compose(self):
            yield RadianceServerPanel(id='panel')
    async def check():
        module = 'ai_toolbox_cockpit.backends.radiance.server'
        with patch(module + '.detect_container_engines', return_value=[]), \
             patch(module + '.load_models', return_value=tuple(models.values())), \
             patch(module + '.get_model', side_effect=models.__getitem__):
            app = TestApp()
            async with app.run_test(size=(140, 48)) as pilot:
                await pilot.pause()
                model = app.query_one('#radiance-model', SearchableSelect)
                image = app.query_one('#radiance-image', SearchableSelect)
                assert image.value == 'radiance-legacy'
                model.value = new.id
                await pilot.pause()
                assert image.value == 'radiance-21'
                assert not app.query_one('#radiance-start', Button).disabled
                model.value = old.id
                await pilot.pause()
                assert image.value == 'radiance-legacy'
                images.pop()
                model.value = new.id
                await pilot.pause()
                assert image.value == ''
                assert app.query_one('#radiance-start', Button).disabled
    asyncio.run(check())


@pytest.mark.parametrize('key_set', [False, True])
def test_iq8r_native_profile_controls_and_start_generate_podman_config(tmp_path, key_set):
    from types import SimpleNamespace
    from ai_toolbox_cockpit.backends.radiance.server_runner import RadianceLaunch
    from textual.widgets import Static
    iq8r = 'radiance-qwen38-27b-iq8r-dflash-c127a341'
    flash = 'radiance-qwen38-flash-iqrv4-679c9432'
    target = tmp_path / 'qwen3.8-27b-iq8r-dflash.rad'
    save_backend_settings('radiance', {'model': iq8r})
    pushed = []
    class TestApp(App):
        active_platform_id = 'r9700'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield RadianceServerPanel(id='panel')
    async def check():
        module = 'ai_toolbox_cockpit.backends.radiance.server'
        environment = {'RADIANCE_API_KEY': 'test-secret'} if key_set else {}
        with patch(module + '.detect_container_engines', return_value=[SimpleNamespace(value='podman')]), \
             patch(module + '.resolved_path', return_value=target), \
             patch(module + '.build_server_launch', side_effect=lambda **kw: RadianceLaunch(['podman', 'run', repr(kw)], 'models: {}\n')) as build, \
             patch.dict('os.environ', environment, clear=False):
            if not key_set:
                import os
                os.environ.pop('RADIANCE_API_KEY', None)
            app = TestApp()
            async with app.run_test(size=(140, 60)) as pilot:
                await pilot.pause()
                panel = app.query_one('#panel', RadianceServerPanel)
                assert app.query_one('#radiance-model', SearchableSelect).value == iq8r
                assert app.query_one('#radiance-profile', SearchableSelect).value == 'tp2-low-ram'
                assert app.query_one('#radiance-speculation', SearchableSelect).value == 'bundled'
                assert app.query_one('#radiance-draft-tokens', Input).value == 'auto'
                assert 'Model default: auto' in str(app.query_one('#radiance-draft-help', Static).render())
                for key, value in [('tp', '2'), ('context', '256000'), ('sessions', '2')]:
                    assert app.query_one(f'#radiance-{key}', Input).value == value
                assert not app.query_one('#radiance-sessions', Input).disabled
                assert app.query_one('#radiance-apikey-row').display
                assert not app.query_one('#radiance-scaling-row').display
                apikey = app.query_one('#radiance-apikey', SearchableSelect)
                assert apikey.value == ('env' if key_set else 'off')
                app.push_screen = lambda screen, callback=None: pushed.append(screen)
                apikey.value = 'env'
                await pilot.pause()
                panel.start()
                if key_set:
                    kwargs = build.call_args.kwargs
                    assert kwargs['api_key_env'] == 'RADIANCE_API_KEY'
                    assert kwargs['draft_tokens'] == 'auto'
                    assert (kwargs['context_size'], kwargs['sessions'], kwargs['tensor_parallel']) == (256000, 2, 2)
                    assert kwargs['image'] == 'docker.io/stilldeadcode/radiance:2.11.0'
                    assert pushed and 'test-secret' not in pushed[0].message
                else:
                    assert not build.called and not pushed
                app.query_one('#radiance-model', SearchableSelect).value = flash
                await pilot.pause()
                # The server-only image runs Flash Next from a native configuration too.
                assert app.query_one('#radiance-apikey-row').display
                assert app.query_one('#radiance-draft-tokens', Input).value == '3'
    asyncio.run(check())


def test_minicpm_dual_gpu_profile_shows_dspark_and_text_only_controls():
    from types import SimpleNamespace
    minicpm = 'radiance-minicpm5-2b-iq8r-5fdbcc99'
    save_backend_settings('radiance', {'model': minicpm})
    class TestApp(App):
        active_platform_id = 'r9700'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield RadianceServerPanel(id='panel')
    async def check():
        module = 'ai_toolbox_cockpit.backends.radiance.server'
        with patch(module + '.detect_container_engines', return_value=[SimpleNamespace(value='podman')]):
            app = TestApp()
            async with app.run_test(size=(140, 60)) as pilot:
                await pilot.pause()
                assert app.query_one('#radiance-model', SearchableSelect).value == minicpm
                profile = app.query_one('#radiance-profile', SearchableSelect)
                assert [value for _, value in profile._options] == ['tp2-low-ram']
                speculation = app.query_one('#radiance-speculation', SearchableSelect)
                assert [label for label, _ in speculation._options] == ['Disabled', 'DSpark']
                assert speculation.value == 'bundled'
                assert app.query_one('#radiance-draft-tokens', Input).value == 'auto'
                for key, value in [('tp', '2'), ('context', '131072'), ('sessions', '2')]:
                    assert app.query_one(f'#radiance-{key}', Input).value == value
                vision = app.query_one('#radiance-vision', SearchableSelect)
                assert vision.value == 'disabled' and vision.disabled
                assert app.query_one('#radiance-apikey-row').display
    asyncio.run(check())


def test_fleet_layout_hides_single_model_controls_and_starts_the_fleet(tmp_path):
    from types import SimpleNamespace
    from textual.widgets import Static
    from ai_toolbox_cockpit.backends.radiance.fleet import load_fleets
    from ai_toolbox_cockpit.backends.radiance.server import SINGLE_MODEL_ROWS, radiance_config_file
    from ai_toolbox_cockpit.backends.radiance.server_runner import RadianceLaunch
    fleet = next(item for item in load_fleets() if item.id == 'r9700-swift-qwen4-minicpm-retrieval')
    save_backend_settings('radiance', {'model': 'radiance-qwen38-27b-iq8r-dflash-c127a341'})
    pushed = []
    class TestApp(App):
        active_platform_id = 'r9700'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield RadianceServerPanel(id='panel')
    async def check():
        module = 'ai_toolbox_cockpit.backends.radiance.server'
        with patch(module + '.detect_container_engines', return_value=[SimpleNamespace(value='podman')]), \
             patch(module + '.resolved_path', side_effect=lambda model, root=None: tmp_path / model.id), \
             patch(module + '.build_fleet_launch', side_effect=lambda **kw: RadianceLaunch(['podman', 'run'], 'models: {}\n')) as build, \
             patch(module + '.run_foreground_server') as run:
            app = TestApp()
            async with app.run_test(size=(160, 60)) as pilot:
                await pilot.pause()
                layout = app.query_one('#radiance-layout', SearchableSelect)
                assert layout.value == 'single'
                assert [value for _, value in layout._options] == [
                    'single', 'r9700-glimmer-minicpm-retrieval', 'r9700-swift-qwen4-minicpm-retrieval']
                assert app.query_one('#radiance-model-row').display
                layout.value = fleet.id
                await pilot.pause()
                assert all(not app.query_one(selector).display for selector in SINGLE_MODEL_ROWS)
                assert app.query_one('#radiance-apikey-row').display
                summary = str(app.query_one('#radiance-fleet-summary', Static).render())
                assert 'swift-qwen4-35b-a3b' in summary and 'always loaded' in summary
                assert 'qwen3-reranker-4b' in summary and 'GPU 1' in summary
                image = app.query_one('#radiance-image', SearchableSelect)
                assert [value for _, value in image._options] == ['r9700-radiance-rocm-10-1']
                context = app.query_one('#radiance-fleet-context-1-0', Input)
                assert context.display or app.query_one('#radiance-fleet-context-row-1-0').display
                assert context.value == '524288'
                assert app.query_one('#radiance-fleet-context-1-1', Input).value == '32768'
                context.value = '1000001'
                requests = app.query_one('#radiance-fleet-sessions-1-0', Input)
                assert requests.value == '2' and app.query_one('#radiance-fleet-sessions-row-1-0').display
                assert not app.query('#radiance-fleet-sessions-1-1')
                requests.value = '1'
                panel = app.query_one('#panel', RadianceServerPanel)
                app.push_screen = lambda screen, callback=None: pushed.append((screen, callback))
                panel.start()
                kwargs = build.call_args.kwargs
                assert kwargs['context_sizes']['radiance-swift-qwen4-35b-a3b-iq8r-df2-292e5e6c'] == 1000001
                assert kwargs['context_sizes']['radiance-qwen3-reranker-4b-22e68366'] == 32768
                assert kwargs['sessions'] == {'radiance-swift-qwen4-35b-a3b-iq8r-df2-292e5e6c': 1}
                assert kwargs['fleet'].id == fleet.id
                assert kwargs['image'] == 'docker.io/stilldeadcode/radiance:2.11.0'
                assert kwargs['config_file'] == radiance_config_file()
                assert set(kwargs['model_paths']) == {member.model_id for member in fleet.members}
                assert 'models: {}' in pushed[0][0].message
                app.suspend = lambda: __import__('contextlib').nullcontext()
                pushed[0][1](True)
                assert radiance_config_file().read_text() == 'models: {}\n'
                assert run.called
                layout.value = 'single'
                await pilot.pause()
                assert app.query_one('#radiance-model-row').display
                assert not app.query_one('#radiance-fleet-summary').display
                assert not app.query_one('#radiance-fleet-context-row-1-0').display
                assert not app.query_one('#radiance-fleet-sessions-row-1-0').display
            reopened = TestApp()
            async with reopened.run_test(size=(160, 60)) as pilot:
                await pilot.pause()
                assert reopened.query_one('#radiance-layout', SearchableSelect).value == fleet.id
                assert reopened.query_one('#radiance-fleet-context-1-0', Input).value == '1000001'
                assert reopened.query_one('#radiance-fleet-sessions-1-0', Input).value == '1'
                assert reopened.query_one('#radiance-fleet-context-row-1-0').display
                reopened.query_one('#panel', RadianceServerPanel).refresh_model_inventory()
                await pilot.pause()
                assert reopened.query_one('#radiance-fleet-context-1-0', Input).value == '1000001'
    asyncio.run(check())


def test_embedding_model_offers_no_drafter_or_thinking_controls():
    from types import SimpleNamespace
    save_backend_settings('radiance', {'model': 'radiance-qwen3-embedding-4b-5cf2132a'})
    class TestApp(App):
        active_platform_id = 'r9700'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield RadianceServerPanel(id='panel')
    async def check():
        module = 'ai_toolbox_cockpit.backends.radiance.server'
        with patch(module + '.detect_container_engines', return_value=[SimpleNamespace(value='podman')]):
            app = TestApp()
            async with app.run_test(size=(140, 60)) as pilot:
                await pilot.pause()
                speculation = app.query_one('#radiance-speculation', SearchableSelect)
                assert [label for label, _ in speculation._options] == ['Disabled']
                assert speculation.disabled and app.query_one('#radiance-draft-tokens', Input).disabled
                assert app.query_one('#radiance-thinking', SearchableSelect).disabled
                assert app.query_one('#radiance-vision', SearchableSelect).disabled
                assert [value for _, value in app.query_one('#radiance-image', SearchableSelect)._options] == ['r9700-radiance-rocm-10-1']
                for key, value in [('tp', '1'), ('context', '32768'), ('sessions', '8')]:
                    assert app.query_one(f'#radiance-{key}', Input).value == value
    asyncio.run(check())


def test_install_user_service_writes_unit_config_and_private_key_then_enables_it(tmp_path):
    import stat
    from types import SimpleNamespace
    from ai_toolbox_cockpit.backends.radiance.fleet import load_fleets
    from ai_toolbox_cockpit.backends.radiance.server import (service_config_file, service_env_file,
                                                             service_unit_file)
    from ai_toolbox_cockpit.backends.radiance.server_runner import RadianceLaunch
    fleet = next(item for item in load_fleets() if item.id == 'r9700-swift-qwen4-minicpm-retrieval')
    save_backend_settings('radiance', {'layout': fleet.id, 'apikey': 'env'})
    pushed = []
    command = ['podman', 'run', '--rm', '-it', '--init', '--name', 'radiance-cockpit-service',
               '-e', 'RADIANCE_API_KEY', '--entrypoint', 'radiance', 'docker.io/stilldeadcode/radiance:2.11.0',
               '--config', '/etc/radiance/radiance.yaml']
    class TestApp(App):
        active_platform_id = 'r9700'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield RadianceServerPanel(id='panel')
    async def check():
        module = 'ai_toolbox_cockpit.backends.radiance.server'
        with patch(module + '.detect_container_engines', return_value=[SimpleNamespace(value='podman')]), \
             patch(module + '.resolved_path', side_effect=lambda model, root=None: tmp_path / model.id), \
             patch(module + '.build_fleet_launch', side_effect=lambda **kw: RadianceLaunch(command, 'models: {}\n')) as build, \
             patch(module + '.shutil.which', return_value='/usr/bin/podman'), \
             patch(module + '.subprocess.run') as run, \
             patch.dict('os.environ', {'RADIANCE_API_KEY': 'service-secret'}):
            app = TestApp()
            async with app.run_test(size=(160, 60)) as pilot:
                await pilot.pause()
                app.push_screen = lambda screen, callback=None: pushed.append((screen, callback))
                app.query_one('#panel', RadianceServerPanel).install_service()
                kwargs = build.call_args.kwargs
                assert kwargs['container_name'] == 'radiance-cockpit-service'
                assert kwargs['config_file'] == service_config_file()
                screen, callback = pushed[0]
                assert 'service-secret' not in screen.message
                assert 'radiance-cockpit.service' in screen.message
                app.suspend = lambda: __import__('contextlib').nullcontext()
                callback(True)
                unit = service_unit_file().read_text()
                assert unit.startswith('[Unit]') and '-it' not in unit.split()
                assert f'EnvironmentFile={service_env_file()}' in unit
                assert service_config_file().read_text() == 'models: {}\n'
                assert service_env_file().read_text() == 'RADIANCE_API_KEY=service-secret\n'
                assert stat.S_IMODE(service_env_file().stat().st_mode) == 0o600
                assert [call.args[0] for call in run.call_args_list] == [
                    ['systemctl', '--user', 'daemon-reload'],
                    ['systemctl', '--user', 'enable', 'radiance-cockpit.service'],
                    ['systemctl', '--user', 'restart', 'radiance-cockpit.service']]
    asyncio.run(check())


def test_fleets_are_offered_only_on_the_platform_their_models_run_on():
    from types import SimpleNamespace
    from ai_toolbox_cockpit.backends.radiance.fleet import load_fleets
    save_backend_settings('radiance', {'layout': load_fleets()[0].id})
    class TestApp(App):
        active_platform_id = 'strix-halo'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield RadianceServerPanel(id='panel')
    async def check():
        module = 'ai_toolbox_cockpit.backends.radiance.server'
        with patch(module + '.detect_container_engines', return_value=[SimpleNamespace(value='podman')]):
            app = TestApp()
            async with app.run_test(size=(140, 60)) as pilot:
                await pilot.pause()
                layout = app.query_one('#radiance-layout', SearchableSelect)
                assert [value for _, value in layout._options] == ['single'] and layout.value == 'single'
                assert app.query_one('#radiance-model-row').display
                panel = app.query_one('#panel', RadianceServerPanel)
                panel.set_platform('r9700')
                await pilot.pause()
                assert len(layout._options) == 1 + len(load_fleets())
    asyncio.run(check())
