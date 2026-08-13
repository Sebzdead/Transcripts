"""Conference subtitle pipeline.

Batch pipeline turning Finished Cuts into fourteen SRT tracks each. Stages are
separate CLI entry points, synchronous, idempotent and resumable; they
communicate only through SQLite and the filesystem.

See IMPLEMENTATION-PLAN.md for the design and CONTEXT.md for vocabulary.
"""

__version__ = "0.1.0"
