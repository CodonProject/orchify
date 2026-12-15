'''Tool metadata used by permissions, profiles and evaluation records.'''

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from orchify.tool import Tool


@dataclass(frozen=True)
class ResourceBinding:
    '''One argument that names a resource governed by a policy.

    Args:
        argument (str): Tool argument name carrying the resource value.
        kind (str): Resource kind; ``'path'`` is understood by the built-in
            permission policy.
        default (Optional[str]): Value used when the optional argument is
            omitted (for example ``grep`` defaults to the workspace root).
        required (bool): Whether the argument must be present for a call.
    '''

    argument: str
    kind: str = 'path'
    default: Optional[str] = None
    required: bool = False

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'argument': self.argument,
            'kind': self.kind,
            'default': self.default,
            'required': self.required,
        }


@dataclass(frozen=True)
class ToolSpec:
    '''One tool plus the metadata a profile declares about it.'''

    tool: Tool
    effects: Tuple[str, ...] = ()
    resources: Tuple[ResourceBinding, ...] = ()
    approval: str = 'policy'

    def __post_init__(self) -> None:
        if not isinstance(self.tool, Tool):
            raise TypeError('ToolSpec.tool must be a Tool')
        object.__setattr__(self, 'effects', tuple(str(item) for item in self.effects))
        object.__setattr__(self, 'resources', tuple(self.resources))
        object.__setattr__(self, 'approval', str(self.approval or 'policy'))

    @property
    def name(self) -> str:
        '''The tool's registered name.'''
        return self.tool.name

    def as_dict(self) -> Dict[str, Any]:
        '''Return a JSON-friendly representation.'''
        return {
            'name': self.name,
            'description': self.tool.description,
            'effects': list(self.effects),
            'resources': [item.as_dict() for item in self.resources],
            'approval': self.approval,
        }


class ToolPack:
    '''Visible tools paired with their metadata.

    Specs without an explicit entry receive a minimal :class:`ToolSpec` with no
    declared effects or resources.
    '''

    def __init__(
        self,
        tools: Optional[Mapping[str, Tool]] = None,
        specs: Optional[Mapping[str, ToolSpec]] = None,
    ) -> None:
        self.tools: Dict[str, Tool] = {}
        self.specs: Dict[str, ToolSpec] = {}
        for name, tool in dict(tools or {}).items():
            if not isinstance(tool, Tool):
                raise TypeError('tools must map names to Tool instances')
            if name != tool.name:
                raise ValueError(
                    f'tool mapping key {name!r} does not match tool name {tool.name!r}'
                )
            self.tools[name] = tool
        for name, spec in dict(specs or {}).items():
            if not isinstance(spec, ToolSpec):
                raise TypeError('specs must map names to ToolSpec instances')
            if spec.name != name:
                raise ValueError(
                    f'tool spec key {name!r} does not match spec name {spec.name!r}'
                )
            self.specs[name] = spec
        for name, tool in self.tools.items():
            if name not in self.specs:
                self.specs[name] = ToolSpec(tool)
        for name, spec in self.specs.items():
            tool = self.tools.get(name)
            if tool is not None and tool is not spec.tool:
                raise ValueError(f'tool spec for {name!r} points at a different Tool')

    @property
    def names(self) -> Tuple[str, ...]:
        '''Visible tool names in mapping order.'''
        return tuple(self.tools.keys())

    def subset(self, names: Iterable[str]) -> 'ToolPack':
        '''Return a pack containing only the named tools.'''
        chosen = [name for name in names if name in self.tools]
        tools = {name: self.tools[name] for name in chosen}
        specs = {
            name: self.specs[name]
            for name in chosen
            if name in self.specs
        }
        return ToolPack(tools, specs)

    def eval_list(self) -> List[Dict[str, Any]]:
        '''Return tool metadata in the order used by evaluation records.'''
        return [
            self.specs[name].as_dict()
            for name in self.tools
            if name in self.specs
        ]
