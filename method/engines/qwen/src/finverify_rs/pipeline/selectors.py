"""Task-local immutable selector previews; evicted f/g IDs are never reused."""
from copy import deepcopy
from .budget import canonical


def identity(fragment):
    # Composite shapes retain all ordered physical refs, including source IDs.
    return canonical({key: fragment[key] for key in ("kind", "text", "ref", "refs") if key in fragment})


class SelectorRegistry:
    def __init__(self, scope, entries=None, definitions=None, counters=None):
        self.scope = deepcopy(scope)
        self.entries = dict(entries or {})
        self.definitions = deepcopy(definitions or {})
        self.counters = dict(counters or {"f": 0, "g": 0})

    def copy(self):
        return SelectorRegistry(self.scope, self.entries, self.definitions, self.counters)

    def preview(self, raw_catalog, *, initial=False):
        registry = self.copy()
        active = {}
        for raw_id, fragment in raw_catalog.items():
            key = identity(fragment)
            selected = registry.entries.get(key)
            if selected is None:
                prefix = "g" if "refs" in fragment else "f"
                if initial:
                    selected = raw_id
                    if not selected.startswith(prefix) or not selected[1:].isdigit():
                        raise ValueError("R031_unrecognized_initial_selector_id")
                else:
                    selected = prefix + f"{registry.counters[prefix]:05d}"
                if selected in registry.definitions:
                    raise ValueError("R031_selector_id_collision")
                registry.counters[prefix] = max(registry.counters[prefix], int(selected[1:]) + 1)
                registry.entries[key] = selected
                registry.definitions[selected] = {**deepcopy(fragment), "fragment_id": selected}
            value = {**deepcopy(fragment), "fragment_id": selected}
            if value != registry.definitions[selected]:
                raise ValueError("R031_selector_identity_changed")
            active[selected] = value
        return registry, active

    def catalog(self, raw_catalog):
        registry, active = self.preview(raw_catalog)
        if registry.entries != self.entries:
            raise ValueError("R031_uncommitted_selector_inventory")
        return active

    def state(self, active=()):
        current = set(active)
        return {"scope": deepcopy(self.scope), "entries": dict(self.entries),
                "definitions": deepcopy(self.definitions), "counters": dict(self.counters),
                "active_ids": sorted(current),
                "tombstones": sorted(set(self.definitions) - current)}
