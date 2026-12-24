"""Per-chat connection choices. Policy and credentials belong to startup.

The main runtime configuration alone cannot represent an unresolved helper,
a live reference or progress through a fallback list. Session owns one Routes;
callers stage explicit changes on a copy before validating and publishing.
No network discovery, approval UI or credential lease belongs here.
"""

import json
from dataclasses import dataclass, field, replace

from . import connections, settings


def export_connection(config):
    """Print only explicit request facts, never derived grants or lease data."""
    descriptor = connections.connection_descriptor_from_config(config) if config else None
    if descriptor is None:
        raise ValueError('Select a connection before exporting it')
    # Discovery URLs in runtime metadata may be derived, not user grants.
    # Ordinary query strings can contain credentials. Only the exact built-in
    # subscription paths have fixed, known query parameters.
    descriptor = replace(descriptor, models_url=None, reasoning_capabilities=config.reasoning_capabilities)
    connections.config_from_named_connection(descriptor)
    if '?' in descriptor.chat_url and (descriptor.credential_ref is None or descriptor.credential_ref.kind == 'env'):
        raise ValueError('Cannot safely export a URL with query parameters')
    fields = descriptor.to_dict()
    for key in ['credential', 'model_status', 'provider_name']:
        del fields[key]
    if descriptor.credential_ref:
        fields['credential_ref'] = descriptor.credential_ref.encode()
    if descriptor.context_capacity:
        fields['context_capacity'] = descriptor.context_capacity.tokens
    lines = ['[connection.exported]']
    for key, value in fields.items():
        if value is not None:
            text = value if isinstance(value, str) else json.dumps(value, allow_nan=False)
            if not text or text.strip() != text or len(text.splitlines()) != 1 or not text.isprintable():
                raise ValueError(f'Cannot safely export {key}')
            lines.append(f'{key} = {text}')
    return '\n'.join(lines)


@dataclass
class Routes:
    source: settings.Settings = field(default_factory=settings.Settings)
    credentials: frozenset = field(default_factory=frozenset)
    # Absence means unresolved. None means follow the policy's fallback now.
    # An unbound main with a runtime configuration is a manual/launch pin.
    choices: dict[str, str | None] = field(default_factory=dict)
    pins: set[str] = field(default_factory=set)
    configs: dict[str, connections.RuntimeConfig] = field(default_factory=dict)

    # A launch override must not rewrite the saved main path on helper use.
    saved_chain: dict[str, str | None] = field(default_factory=dict)
    saved_pins: frozenset[str] = field(default_factory=frozenset)

    def copy(self):
        return replace(self, choices=self.choices.copy(), pins=self.pins.copy(), configs=self.configs.copy())

    def available(self, name):
        reference = self.source.named_connections[name].credential_ref
        return reference is None or reference in self.credentials

    def names(self, purpose):
        names = self.source.named_connections if purpose == 'main' else self.source.selections[purpose].candidates
        return [name for name in names if self.available(name)]

    def label(self, name):
        desc = self.source.named_connections[name]
        return f'{name}: {desc.model} ({desc.provider_id or desc.chat_url})'

    def status(self, purpose, main):
        owner = self.owner(purpose)
        selection = self.choices.get(owner)
        policy = self.source.selections[owner]
        if selection is not None:
            detail = self.label(selection)
            if owner in self.pins:
                detail += ' [pinned]'
            elif policy.candidates and selection != policy.candidates[0]:
                detail += f' [fallback from {policy.candidates[0]}]'
        elif owner == 'main':
            if main is None:
                detail = 'disconnected'
            else:
                provider = main.chat_provider
                detail = f'{main.model} ({provider.provider_id or provider.chat_url}) [pinned]'
        elif policy.candidates:
            detail = 'not selected yet: ' + ', '.join(policy.candidates)
        else:
            detail = 'inherits ' + policy.fallback
        return detail if owner == purpose else f'via {owner}: {detail}'

    def config(self, name):
        if not self.available(name):
            raise ValueError(f"Credential for connection {name} is unavailable")
        if name not in self.configs:
            self.configs[name] = connections.config_from_named_connection(self.source.named_connections[name])
        return self.configs[name]

    def owner(self, purpose):
        # Inspect without selecting. This also lets a change to an inherited
        # target check whether it would affect the active main conversation.
        while purpose in self.choices and self.choices[purpose] is None:
            purpose = self.source.selections[purpose].fallback
        return purpose

    def effective_config(self, purpose, main=None):
        if purpose == 'main' and main is not None:
            return main
        policy = self.source.selections[purpose]
        if purpose not in self.choices:
            name = next((name for name in policy.candidates if self.available(name)), None)
            if name is None and policy.fallback is None:
                raise ValueError(f"No available connection for {purpose}")
            self.choices[purpose] = name
        name = self.choices[purpose]
        if name is not None:
            return self.config(name)
        return self.effective_config(policy.fallback, main)

    def override_for_launch(self, state):
        self.restore(state)
        purpose = 'main'
        while purpose in self.choices:
            name = self.choices[purpose]
            self.saved_chain[purpose] = name
            if name is not None:
                break
            purpose = self.source.selections[purpose].fallback
        self.saved_pins = frozenset(self.pins.intersection(self.saved_chain))
        self.choices.pop('main', None)
        self.pins.discard('main')

    def manual_main(self):
        self.saved_chain = {}
        self.saved_pins = frozenset()
        self.choices.pop('main', None)
        self.pins.discard('main')

    def select(self, purpose, name, main):
        """Pin a named choice, or reset to policy. Use on a staged copy."""
        policy = self.source.selections[purpose]
        if purpose == "main":
            self.manual_main()
        self.pins.discard(purpose)
        self.choices.pop(purpose, None)
        if name is not None:
            if name not in self.source.named_connections or (purpose != 'main' and name not in policy.candidates):
                raise ValueError(f"Connection is not configured for {purpose}")
            self.choices[purpose] = name
            self.pins.add(purpose)
        return self.effective_config(purpose, None if purpose == 'main' else main)

    def fallback(self, purpose, main):
        """Try the next distinct route, without disturbing a running request."""
        owner = self.owner(purpose)
        # A helper may inherit main's current choice but never advance it.
        # Check each owner: a duplicate can lead here through a shared helper.
        if purpose != 'main' and owner == self.owner('main'):
            return None
        current = self.choices.get(owner)
        if current is None or owner in self.pins:
            return None
        policy = self.source.selections[owner]
        staged = self.copy()
        # Distinct local names may describe the same request. Include the
        # exhausted prefixes before any live reference in this chain.
        prefix = []
        ancestor = purpose
        while ancestor != owner:
            parent = self.source.selections[ancestor]
            prefix.extend(parent.candidates)
            ancestor = parent.fallback
        start = policy.candidates.index(current) + 1
        prefix.extend(policy.candidates[:start])
        previous = [staged.config(name) for name in prefix if staged.available(name)]
        for name in policy.candidates[start:]:
            if staged.available(name) and staged.config(name) not in previous:
                staged.choices[owner] = name
                return staged
        if policy.fallback is not None:
            staged.choices[owner] = None
            try:
                target = staged.effective_config(policy.fallback, main)
            except ValueError:
                return None
            if target not in previous:
                return staged
            # Only the first choice at the next owner repeated. Keep the
            # original purpose so its exhausted prefix still counts. Each
            # step follows another edge in the validated acyclic policy.
            return staged.fallback(purpose, main)
        return None

    def snapshot(self):
        choices = self.choices | self.saved_chain
        pins = self.pins.difference(self.saved_chain) | self.saved_pins
        if not choices or not self.source.named_connections:
            return None
        return {"policy": self.source.routing_digest(), "choices": choices, "pins": sorted(pins)}

    def restore(self, state):
        """A log may remember a position but cannot supply a connection.

        Even with a matching digest (not a signature), validate each edge
        against current trusted policy. Main pins also need saved-chat consent.
        """
        saved = state.get('model_selections')
        if saved is None:
            return
        if not isinstance(saved, dict) or not isinstance(saved.get('policy'), str):
            raise ValueError('Saved model selection settings have changed; select a connection again')
        choices = saved.get('choices')
        pins = saved.get('pins')
        if (not isinstance(choices, dict) or not isinstance(pins, list)
                or any(not isinstance(key, str) or key not in choices for key in pins)):
            raise ValueError('Invalid saved model selections')
        for purpose, name in choices.items():
            policy = self.source.selections.get(purpose)
            if policy is None:
                raise ValueError('Unknown saved selection purpose')
            if name is None:
                if policy.fallback is None or purpose in pins:
                    raise ValueError('Invalid saved inheritance')
            elif (not isinstance(name, str) or name not in self.source.named_connections
                  or (name not in policy.candidates and not (purpose == 'main' and purpose in pins))):
                raise ValueError('Saved connection is not permitted by current policy')
        if saved['policy'] != self.source.routing_digest():
            # Adding an unused helper changes the whole policy digest. Only
            # main has a saved descriptor to check for reuse of its name.
            main = choices.get('main')
            if (len(choices) != 1 or main is None or
                    connections.connection_descriptor_from_config(self.config(main)).to_dict() != state.get('connection')):
                raise ValueError('Saved model selection settings have changed; select a connection again')
        self.choices = choices.copy()
        self.pins = set(pins)

    def restored_main(self, descriptor):
        if 'main' not in self.choices:
            return None
        config = self.effective_config('main')
        if connections.connection_descriptor_from_config(config) != descriptor:
            raise ValueError('Saved main connection does not match the configured selection')
        return config
