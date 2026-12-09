"""Teacher lookup by name, used by run.py."""

from common.interfaces import Teacher
from teacher.exp3 import EXP3Teacher
from teacher.linucb import DLinUCBTeacher
from teacher.uniform import UniformTeacher

TEACHERS = {
    "uniform": UniformTeacher,
    "exp3": EXP3Teacher,
    "dlinucb": DLinUCBTeacher,
}


def make_teacher(name: str, seed: int, **kwargs) -> Teacher:
    try:
        cls = TEACHERS[name]
    except KeyError:
        raise ValueError(f"unknown teacher {name!r}; choose from {sorted(TEACHERS)}") from None
    return cls(seed=seed, **kwargs)
