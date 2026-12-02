"""Regenerate all generated pack content."""
import runpy, os
here = os.path.dirname(os.path.abspath(__file__))
for name in ("gen_content.py", "gen_textures.py", "gen_entities.py"):
    runpy.run_path(os.path.join(here, name), run_name="__main__")
