/*
Keeps the menu at the top of the website on one line: the entries that don't fit next to the search go into "More", the
last ones first. The theme only knows a fixed number of entries before its own "More", for every width of the window.
*/
document.addEventListener("DOMContentLoaded", () => {
  const header = document.querySelector(".bd-header");
  const menu = header?.querySelector(".bd-navbar-elements");
  if (!menu) return;

  // An entry like "Getting started" stays on one line
  menu.style.whiteSpace = "nowrap";
  const entries = [...menu.children];
  const more = document.createElement("li");
  more.className = "nav-item dropdown";
  more.innerHTML = `
    <button class="btn dropdown-toggle nav-item" type="button" data-bs-toggle="dropdown" aria-expanded="false"
            aria-controls="more-links">More</button>
    <ul id="more-links" class="dropdown-menu"></ul>`;
  const moreEntries = more.querySelector("ul");

  function setInMore(entry, inMore) {
    // The classes the theme gives the entries of the menu and those of its own "More"
    entry.classList.toggle("nav-item", !inMore);
    entry.querySelector("a").classList.toggle("dropdown-item", inMore);
  }

  function arrange() {
    // The entries fit if the header is as high as without them, a second line makes it higher
    menu.replaceChildren();
    const height = header.offsetHeight;
    entries.forEach((entry) => setInMore(entry, false));
    menu.append(...entries);
    // Narrow windows hide the menu, their sidebar has all entries
    if (menu.offsetParent === null || header.offsetHeight <= height) return;
    menu.append(more);
    for (const entry of entries.slice(1).reverse()) {
      setInMore(entry, true);
      moreEntries.prepend(entry);
      if (header.offsetHeight <= height) return;
    }
  }

  arrange();
  window.addEventListener("resize", arrange);
  // The entries change their width with the font
  document.fonts.ready.then(arrange);
});
