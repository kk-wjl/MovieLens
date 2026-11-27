const search = document.querySelector("#search");
const choices = document.querySelector("#choices");
const selectedList = document.querySelector("#selected");
const results = document.querySelector("#recommendations");
const status = document.querySelector("#status");
const rankingStatus = document.querySelector("#ranking-status");
const popularButton = document.querySelector("#popular");
const personalizedButton = document.querySelector("#personalized");
let mode = "popular";
let rankingVersion = 0;

const selectionKey = "movie-rec-likes";
let catalog = [];
let byId = new Map();
let selected = new Set();
let feedback = {};
const pending = new Set();

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function label(movie) {
  return movie.year ? movie.title + " (" + movie.year + ")" : movie.title;
}

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error("Request failed: " + response.status);
  return response.json();
}

function renderChoices() {
  const query = search.value.trim().toLowerCase();
  const matches = catalog.filter(movie => !selected.has(movie.id) && label(movie).toLowerCase().includes(query)).slice(0, 5);
  document.querySelector("#search-hint").textContent =
    matches.length ? (query ? "Search results" : "Popular titles to start with") : "No matching movies to add";
  choices.replaceChildren(...matches.map(movie => {
    const row = element("li");
    const button = element("button", undefined, "choice");
    button.append(element("span", label(movie)), element("span", "＋"));
    button.setAttribute("aria-label", "Add " + label(movie));
    button.addEventListener("click", event => {
      selected.add(movie.id);
      search.value = "";
      updateSelection(event.detail === 0);
    });
    row.append(button);
    return row;
  }));
}

function updateSelection(restoreKeyboardFocus) {
  try {
    localStorage.setItem(selectionKey, JSON.stringify([...selected]));
  } catch {
    // Selection still works for the current page.
  }
  render();
  if (restoreKeyboardFocus) search.focus({preventScroll: true});
}

function render() {
  document.querySelector("#count").textContent = selected.size + " selected";
  selectedList.replaceChildren(...[...selected].map(id => {
    const row = element("li");
    const title = label(byId.get(id));
    const button = element("button", title + " ×");
    button.setAttribute("aria-label", "Remove " + title);
    button.addEventListener("click", event => {
      selected.delete(id);
      updateSelection(event.detail === 0);
    });
    row.append(button);
    return row;
  }));
  renderChoices();
  renderRanking();
}

function showRecommendations(recommendations) {
  document.querySelector("#result-count").textContent =
    recommendations.length + (recommendations.length === 1 ? " movie" : " movies");
  results.replaceChildren(...recommendations.map(renderRecommendation));
}

async function renderRanking() {
  const version = ++rankingVersion;
  const personalized = mode === "personalized";
  popularButton.setAttribute("aria-pressed", String(!personalized));
  personalizedButton.setAttribute("aria-pressed", String(personalized));
  document.querySelector("#result-title").textContent = personalized ? "Personalized picks" : "Popular picks";
  document.querySelector("#ranking-note").textContent = personalized
    ? "Ranked by average similarity to your favorites. Scores range from 0 to 1."
    : "Ranked by high ratings in MovieLens. Your picks are skipped.";
  rankingStatus.textContent = "";
  if (!personalized) {
    results.style.minHeight = "";
    showRecommendations(catalog.filter(movie => !selected.has(movie.id)).slice(0, 10));
    return;
  }
  // Keep the page from shrinking while the replacement list is loading.
  results.style.minHeight = selected.size ? results.offsetHeight + "px" : "";
  results.replaceChildren();
  document.querySelector("#result-count").textContent = "";
  if (!selected.size) {
    rankingStatus.textContent = "Add at least one favorite to see personalized picks.";
    return;
  }

  rankingStatus.textContent = "Finding similar movies…";
  try {
    const picks = await request("/api/personalized", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({selected_ids: [...selected]})
    });
    if (version !== rankingVersion) return;
    rankingStatus.textContent = picks.length ? "" : "No more movies to recommend.";
    showRecommendations(picks.map(pick => ({...byId.get(pick.movie_id), match: pick})));
  } catch {
    if (version === rankingVersion) rankingStatus.textContent = "Could not load personalized picks. Try again or switch to Popular picks.";
  } finally {
    if (version === rankingVersion) results.style.minHeight = "";
  }
}

function renderRecommendation(movie, index) {
  const row = element("li", undefined, "result");
  const details = element("div");
  const metadata = [movie.year, ...movie.genres].filter(Boolean);
  details.append(element("div", movie.title, "movie-name"), element("div", metadata.join(" · "), "meta"));
  if (movie.plot) {
    const plot = element("p", movie.plot.text + " ", "plot-preview");
    const source = element("a", "Source", "plot-source");
    source.href = "https://en.wikipedia.org/?curid=" + encodeURIComponent(movie.plot.wikipedia_id);
    source.target = "_blank";
    source.rel = "noopener noreferrer";
    source.setAttribute("aria-label", "Plot source for " + label(movie));
    plot.append(source);
    details.append(plot);
  } else {
    details.append(element("p", "Plot summary unavailable.", "plot-unavailable"));
  }
  if (movie.match) {
    details.append(element("div", "Avg. similarity: " + movie.match.score.toFixed(3), "match-score"));
  }
  const actions = element("div", undefined, "actions");
  const buttons = [
    ["✓", "Good recommendation", "want_to_watch"],
    ["✕", "Bad recommendation", "not_interested"]
  ].map(([icon, title, reaction]) => {
    const button = element("button", icon);
    button.type = "button";
    button.title = title;
    button.setAttribute("aria-label", title + " · " + label(movie));
    button.dataset.reaction = reaction;
    button.disabled = pending.has(movie.id);
    button.addEventListener("click", async () => {
      const next = feedback[movie.id] === reaction ? null : reaction;
      pending.add(movie.id);
      buttons.forEach(item => { item.disabled = true; });
      try {
        const saved = await request("/api/feedback", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({movie_id: movie.id, reaction: next})
        });
        feedback[movie.id] = saved.reaction;
        updateButtons();
        status.textContent = next ? "Saved " + title.toLowerCase() + " for " + movie.title + "." : "Removed feedback for " + movie.title + ".";
      } catch {
        status.textContent = "Could not save feedback. Please try again.";
      } finally {
        pending.delete(movie.id);
        if (button.isConnected) {
          buttons.forEach(item => { item.disabled = false; });
          if (document.activeElement === document.body) button.focus();
        } else {
          render();
        }
      }
    });
    return button;
  });

  function updateButtons() {
    buttons.forEach(button => {
      button.setAttribute("aria-pressed", String(feedback[movie.id] === button.dataset.reaction));
    });
  }

  updateButtons();
  actions.append(...buttons);
  row.append(element("span", String(index + 1).padStart(2, "0"), "position"), details, actions);
  return row;
}

async function start() {
  try {
    [catalog, feedback] = await Promise.all([request("/api/catalog"), request("/api/feedback")]);
    byId = new Map(catalog.map(movie => [movie.id, movie]));
    try {
      const saved = JSON.parse(localStorage.getItem(selectionKey) || "[]");
      if (Array.isArray(saved)) selected = new Set(saved.filter(id => byId.has(id)));
    } catch {
      // Ignore an unreadable or inaccessible saved selection.
    }
    status.textContent = "";
    search.disabled = false;
    search.addEventListener("input", renderChoices);
    for (const button of [popularButton, personalizedButton]) {
      button.disabled = false;
      button.addEventListener("click", () => {
        mode = button.id;
        status.textContent = "";
        renderRanking();
      });
    }
    render();
  } catch {
    status.textContent = "Could not load the movie catalog. Check that the local server is running, then refresh.";
  }
}

start();
