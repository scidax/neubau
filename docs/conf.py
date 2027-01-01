"""Build the docs into a website with Sphinx.

`python -m sphinx -W --keep-going -b html docs docs/_build/html` in the environment of
`poetry install --with docs`. The pages are plain Markdown that GitHub shows as well. What only the
website has is added here: the navigation, from the links of the index pages, and the links to files
outside of `docs`, which lead to GitHub.
"""

from importlib.metadata import version as installed_version
from pathlib import Path, PurePosixPath
import posixpath
import re

from sphinx.application import Sphinx

DOCS_FOLDER = Path(__file__).resolve().parent
REPOSITORY = "https://github.com/scidax/neubau"
# The pages of the top menu that have no pages below them
SINGLE_PAGES = ("guides/troubleshooting", "CONTRIBUTING")

project = "neubau"
author = "The neubau contributors"
version = release = installed_version("neubau")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
]
# Two pages that moved keep a short note at their old address on GitHub, for links from PyPI
exclude_patterns = ["_build", "architecture.md", "roadmap.md"]
# The anchors of the headings are those of GitHub
myst_heading_anchors = 6
myst_fence_as_directive = ["mermaid"]
mermaid_light_theme = "neutral"

# The docstrings write code in single and in double backticks
default_role = "code"
autodoc_member_order = "bysource"
# A class of a node or network would otherwise repeat the long docstrings of torch.nn.Module
autodoc_inherit_docstrings = False
autodoc_typehints = "signature"
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_preserve_defaults = True
python_use_unqualified_type_names = True

html_theme = "pydata_sphinx_theme"
html_title = f"neubau {release} documentation"
# Where the workflow docs.yml publishes the website, for search engines
html_baseurl = "https://scidax.github.io/neubau/"
html_theme_options = {
    "logo": {"image_light": "resources/logo_light.svg", "image_dark": "resources/logo_dark.svg", "text": "neubau"},
    "github_url": REPOSITORY,
    # All of them, top_menu.js moves those that do not fit into "More"
    "header_links_before_dropdown": 100,
    "navbar_align": "left",
    "show_prev_next": True,
    # The front page has no list of its headings beside it, and the single pages have theirs on the left
    "secondary_sidebar_items": {"**": ["page-toc"], "index": [], **{page: [] for page in SINGLE_PAGES}},
    "footer_start": ["copyright"],
    "footer_end": [],
}
html_favicon = "resources/logo.svg"
templates_path = ["resources/templates"]
# A section lists its pages on the left. A single page lists its sections there instead
html_sidebars = {page: ["sidebar-collapse", "page-sections"] for page in SINGLE_PAGES}
html_static_path = ["resources/top_menu.js", "resources/style.css"]
html_js_files = ["top_menu.js"]
html_css_files = ["style.css"]
html_show_sourcelink = False


def pages_below(page: str, text: str) -> list[str]:
    """Return the pages that the index page ``page`` links to in its folder or below, in the order of the links.

    A page below another index page that ``page`` links to is left out, since that one has it in its own list.
    """

    folder = posixpath.dirname(page)
    pages: list[str] = []
    for target in re.findall(r"\]\(([^)#\s:]+)\.md\)", text):
        path = posixpath.normpath(posixpath.join(folder, target))
        if PurePosixPath(path).is_relative_to(folder) and not path.startswith("..") and path not in pages:
            pages.append(path)
    sections = [posixpath.dirname(path) for path in pages if posixpath.basename(path) == "index"]
    return [
        path
        for path in pages
        if posixpath.basename(path) == "index" or not any(path.startswith(f"{section}/") for section in sections)
    ]


def website_target(page: str, target: str) -> str:
    """Return the target of a link on ``page``: a page on GitHub for files outside of `docs`, else ``target``."""

    path, _, anchor = target.partition("#")
    if not path or ":" in path:
        return target
    file = (DOCS_FOLDER / page).parent.joinpath(path).resolve()
    if file.is_relative_to(DOCS_FOLDER):
        return target
    kind = "tree" if file.is_dir() else "blob"
    link = f"{REPOSITORY}/{kind}/main/{file.relative_to(DOCS_FOLDER.parent).as_posix()}"
    return f"{link}#{anchor}" if anchor else link


def prepare_page(app: Sphinx, page: str, source: list[str]) -> None:
    """Point links to files outside of `docs` at GitHub, and give index pages the navigation their links describe.

    Sphinx calls it with the text of every page it reads. Images stay as they are, since Sphinx copies them.
    """

    text = re.sub(
        r"(!\[[^\]]*)?\]\(([^)\s]+)\)",
        lambda link: link[0] if link[1] else f"]({website_target(page, link[2])})",
        source[0],
    )
    if page == "index":
        # Part of the page instead of an image, the drawing follows the theme chosen on the website
        drawing = (DOCS_FOLDER / "resources" / "drawing.svg").read_text(encoding="utf-8")
        text = re.sub(r"!\[[^\]]*\]\(resources/drawing\.svg\)", lambda _: f"```{{raw}} html\n{drawing}```", text)
    if posixpath.basename(page) == "index":
        entries = "\n".join(f"/{name}" for name in pages_below(page, source[0]))
        text += f"\n\n```{{toctree}}\n:hidden:\n:maxdepth: 2\n\n{entries}\n```\n"
    source[0] = text


def setup(app: Sphinx) -> None:
    """Register the changes to the pages that only the website needs."""

    app.connect("source-read", prepare_page)
