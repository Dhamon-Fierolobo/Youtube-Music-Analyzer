"""Single source of truth for the package version (audit issue #32).

Previously ``1.0.0`` was duplicated in pyproject.toml, __init__.py,
pipeline.ANALYZER_VERSION and models.Metadata defaults — four places that
could silently drift apart. Everything now derives from this module:

- ``youtube_music_analyzer.__version__`` re-exports it;
- ``pipeline.ANALYZER_VERSION`` aliases it;
- ``Metadata.analyzer_version``'s default reads it;
- pyproject.toml pulls it via ``[tool.setuptools.dynamic]``.

Keep this module dependency-free so importing it can never be circular.
"""

__version__ = "1.0.0"