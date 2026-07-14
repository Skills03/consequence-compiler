"""Irreducible hard-action kernel; learning belongs outside this file."""

from dataclasses import dataclass, field

ALIAS, OWN, POINT, DELETE_OWN, DELETE_POINT, NOOP = range(6)
STOP = 3
PROGRAMS = ((ALIAS,), (OWN,), (POINT,), (ALIAS, OWN), (OWN, POINT), (ALIAS, OWN, POINT))


@dataclass
class World:
    aliases: dict = field(default_factory=dict)
    owned: dict = field(default_factory=dict)
    points: dict = field(default_factory=dict)

    def act(self, action, key, value=None):
        if action == ALIAS:
            for endpoint in (key, value):
                previous = self.aliases.pop(endpoint, None)
                if previous is not None and self.aliases.get(previous) == endpoint:
                    self.aliases.pop(previous)
            self.aliases[key], self.aliases[value] = value, key
        elif action == OWN:
            self.owned[key] = value
        elif action == POINT:
            self.points[key] = value
        elif action == DELETE_OWN:
            self.owned.pop(key, None)
        elif action == DELETE_POINT:
            self.points.pop(key, None)

    def read(self, action, key):
        if key is None:
            return None
        if action == ALIAS:
            return self.aliases.get(key)
        if action == OWN:
            return self.owned.get(key)
        if action == POINT:
            return self.points.get(key)
        raise ValueError(f"invalid read action: {action}")

    def run(self, start, program):
        state = start
        for action in program:
            if action == STOP:
                break
            state = self.read(action, state)
        return state


def discover_program(world, start, target, programs=PROGRAMS):
    """Return a program only when its observed consequence is unique."""
    matches = [program for program in programs if world.run(start, program) == target]
    return matches[0] if len(matches) == 1 else None


def build(effects):
    world = World()
    for effect in effects:
        world.act(*effect)
    return world


def _self_test():
    person, alias, item, old_item, place = "person", "alias", "item", "old", "place"
    world = build(((ALIAS, person, alias), (OWN, person, old_item), (OWN, person, item),
                   (POINT, item, place), (NOOP, person, place)))
    assert world.run(alias, (ALIAS, OWN, POINT)) == place
    assert discover_program(world, alias, item) == (ALIAS, OWN)
    world.act(DELETE_POINT, item, place)
    assert world.run(alias, (ALIAS, OWN, POINT)) is None


if __name__ == "__main__":
    _self_test()
    print("action quotient core: ok")
