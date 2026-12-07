# Marc Zhang: portfolio

Personal portfolio, served by GitHub Pages at https://marczhg.github.io.

## Structure

```
.
├── index.html      # the website (static: HTML / CSS / JS, no build step)
├── styles.css
├── script.js
├── .nojekyll       # tells GitHub Pages to serve files as-is (no Jekyll)
└── AI-Twin/        # the AI chatbot shown on the site, deployed separately
                    # as a Hugging Face Space (see AI-Twin/README.md)
```

## Website

No dependencies: open `index.html` in a browser.
Pushing to `main` publishes the site.

## AI Twin

A Python (Gradio + OpenAI) app, embedded in the site through an iframe.
Pushing to GitHub does **not** redeploy it: upload `AI-Twin/` to the
Hugging Face Space instead.

```bash
cd AI-Twin
uv sync
uv run python app.py
```
