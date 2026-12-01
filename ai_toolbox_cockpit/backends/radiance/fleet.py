"""Radiance fleets: several curated models served by one Radiance process.

The fleet keys follow Radiance's fleet configuration (core/fleet/config.cpp):
`pin`, `priority`, `cards`, `ttl` and `park: {ram: never}` per model, with the
scheduler and memory levels shared by every model.
"""
from dataclasses import dataclass
import re

from ai_toolbox_cockpit.catalog import load_model_catalog
from .model_manager import RadianceModel, get_model, load_models

_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
_DURATION = re.compile(r'[1-9][0-9]*(?:ms|s|m|h)')


def _positive(value, field: str, *, allow_none: bool = True) -> None:
    if value is None and allow_none:
        return
    if type(value) is not int or value < 1:
        raise ValueError(f'Radiance fleet {field} must be a positive integer.')


@dataclass(frozen=True)
class RadianceFleetMember:
    model_id: str
    tensor_parallel: int
    cards: tuple[int, ...] = ()
    pin: bool = False
    priority: int = 0
    idle_unload: str | None = None
    sessions: int | None = None
    context_size: int | None = None
    max_batched_tokens: int | None = None
    profile: str = 'default'
    label: str = ''
    sessions_label: str = ''

    @classmethod
    def from_entry(cls, entry: dict) -> 'RadianceFleetMember':
        if not isinstance(entry, dict):
            raise ValueError('Invalid Radiance fleet member.')
        values = dict(entry)
        values['cards'] = tuple(values.get('cards', ()))
        try:
            member = cls(**values)
        except TypeError as error:
            raise ValueError('Invalid Radiance fleet member fields.') from error
        if not isinstance(member.model_id, str) or not member.model_id:
            raise ValueError('Radiance fleet members name a curated model.')
        if type(member.tensor_parallel) is not int or member.tensor_parallel not in {1, 2, 4}:
            raise ValueError('Invalid Radiance fleet GPU count.')
        if any(type(card) is not int or not 0 <= card <= 63 for card in member.cards) \
                or len(set(member.cards)) != len(member.cards):
            raise ValueError('Radiance fleet cards must be distinct GPU indices.')
        if member.cards and len(member.cards) != member.tensor_parallel:
            raise ValueError('A Radiance fleet member lists one GPU per tensor-parallel rank.')
        if type(member.pin) is not bool or type(member.priority) is not int:
            raise ValueError('Invalid Radiance fleet pin or priority.')
        if member.idle_unload is not None and (
            not isinstance(member.idle_unload, str) or not _DURATION.fullmatch(member.idle_unload)
        ):
            raise ValueError('Radiance idle unload times look like 15m, 600s or 2h.')
        if member.pin and member.idle_unload is not None:
            raise ValueError('A pinned Radiance model is never unloaded.')
        for field in ('sessions', 'context_size', 'max_batched_tokens'):
            _positive(getattr(member, field), field.replace('_', ' '))
        if not isinstance(member.profile, str):
            raise ValueError('Invalid Radiance fleet profile.')
        for label in (member.label, member.sessions_label):
            if not isinstance(label, str) or len(label) > 23:
                raise ValueError('Radiance fleet labels fit the 23-character label column.')
        return member


@dataclass(frozen=True)
class RadianceFleet:
    id: str
    name: str
    toolbox_ids: tuple[str, ...]
    members: tuple[RadianceFleetMember, ...]
    description: str = ''
    gpu_headroom_mib: int | None = None
    load_timeout_s: int | None = None
    swap_hold_s: int | None = None

    @classmethod
    def from_entry(cls, entry: dict, models: dict[str, RadianceModel] | None = None) -> 'RadianceFleet':
        if not isinstance(entry, dict):
            raise ValueError('Invalid Radiance fleet.')
        values = dict(entry)
        raw_members = values.get('members')
        if not isinstance(raw_members, (list, tuple)) or not raw_members:
            raise ValueError('A Radiance fleet needs at least one model.')
        values['members'] = tuple(RadianceFleetMember.from_entry(item) for item in raw_members)
        values['toolbox_ids'] = tuple(values.get('toolbox_ids', ()))
        try:
            fleet = cls(**values)
        except TypeError as error:
            raise ValueError('Invalid Radiance fleet fields.') from error
        if not isinstance(fleet.id, str) or not re.fullmatch(r'[a-z0-9][a-z0-9-]*', fleet.id):
            raise ValueError('Invalid Radiance fleet ID.')
        if not isinstance(fleet.name, str) or not fleet.name.strip() or not isinstance(fleet.description, str):
            raise ValueError('Radiance fleets require a visible name.')
        if not fleet.toolbox_ids or any(not isinstance(item, str) or not re.fullmatch(r'[a-z0-9][a-z0-9-]*', item)
                                        for item in fleet.toolbox_ids):
            raise ValueError('Radiance fleets name their compatible toolboxes.')
        for field in ('load_timeout_s', 'swap_hold_s'):
            _positive(getattr(fleet, field), field.replace('_', ' '))
        if fleet.gpu_headroom_mib is not None and (type(fleet.gpu_headroom_mib) is not int or fleet.gpu_headroom_mib < 0):
            raise ValueError('Invalid Radiance fleet GPU headroom.')
        if not any(member.pin for member in fleet.members):
            raise ValueError('A Radiance fleet keeps at least one pinned model loaded.')
        models = models if models is not None else {model.id: model for model in load_models()}
        names = []
        for member in fleet.members:
            model = models.get(member.model_id)
            if model is None:
                raise ValueError(f'Radiance fleet model {member.model_id} is not in the catalogue.')
            if model.config_format != 'native-yaml':
                raise ValueError('Radiance fleets need native YAML models.')
            model.serving_profile(member.profile)
            names.append(model.config_name)
        if len(set(names)) != len(names) or any(not _NAME.fullmatch(name) for name in names):
            raise ValueError('Radiance fleet model names must be unique.')
        if len({member.model_id for member in fleet.members}) != len(fleet.members):
            raise ValueError('A Radiance fleet lists each model once.')
        return fleet

    def models(self) -> list[tuple[RadianceFleetMember, RadianceModel]]:
        return [(member, get_model(member.model_id)) for member in self.members]


def load_fleets() -> tuple[RadianceFleet, ...]:
    config = load_model_catalog().backends['radiance'].config
    models = {model.id: model for model in load_models()}
    return tuple(RadianceFleet.from_entry(entry, models) for entry in config.get('fleets', ()))


def get_fleet(fleet_id: str) -> RadianceFleet:
    for fleet in load_fleets():
        if fleet.id == fleet_id:
            return fleet
    raise ValueError('Select a curated Radiance fleet.')
