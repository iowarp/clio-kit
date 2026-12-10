"""The engine half: the files that run inside the engine's own environment.

They are started by path, not imported as a package there, so each imports its
siblings by bare name. ``memory`` and ``volume_file`` use only the standard
library, and the front imports them too.
"""
