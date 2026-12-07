# Updating Life

The site is Jekyll. Preview with `bundle exec jekyll serve` and open the local address it prints. Push changes to `master` to run the existing GitHub Pages deployment workflow.

- **Landing covers:** edit `_data/life_sections.yml`. Set `cover` to an image under `assets/`, and update its `alt` text. The `title`, `description`, and `url` are also editable.
- **Photography:** existing photographs are in `_data/photos.yml` and `_data/highway1_photos.yml`; their order and captions are preserved. Add extra individual media or links to collections in `_data/life_photography_extra.yml`. Store image files under `assets/img/photography/` and videos under `assets/video/photography/`.
- **Latte Art:** add entries to `_data/life_latte.yml`; the current photos live under `assets/img/blog/latte-art/`. Add an illustration as `image`, a video as `video`, or a collection as `url` and (optionally) `cover`.
- **Piano:** add entries to `_data/life_piano.yml`. Each may include `title`, `composer`, `description`, `image`, `audio`, `video`, `related_url`, and `related_label`; all are optional. Store media in `assets/img/` or `assets/video/` (and audio in `assets/audio/`).
- **Reading:** add books to `_data/life_reading.yml`. Each may have `title`, `author`, `date`, an `image` cover, and a `notes` list. Add more notes to that list over time. A note may contain `date`, `text` (Markdown), `quote`, `attribution`, `related_url`, and `related_label`.
- **Featured visual essay.** Set `featured: true` on the Reading entry you want to highlight. Give it a `url`, `image`, `subtitle`, `date`, ISO `datetime`, `format`, and `excerpt`. The five chapters, reflection text, and illustration references for *What Remains When the World Changes* live in `_data/reading_journal.yml`. Keep the original notes outside the site source until they are approved for publication.

Use site-root paths such as `/assets/img/photography/example.jpg`. Image entries support `alt` text, and optional `width` and `height` in pixels for lightbox sizing; without dimensions the viewer uses the loaded image's natural size. Video and audio use browser controls and do not autoplay. Optional `caption` and `related_url` fields are supported on media entries.

For a collection, create a Markdown file under `_pages/` with front matter like the following, then add a `url` pointing to its permalink and an optional `cover` to the appropriate data file. Items can combine image, video, audio, title, caption, description, and related link fields. Do not include `items` in a normal gallery item unless it is a collection page.

```yaml
---
layout: life-collection
title: A collection title
permalink: /life/photography/my-collection/
items:
  - image: /assets/img/photography/example.jpg
    alt: A description of the photo
  - video: /assets/video/photography/example.m4v
    title: A short film
---
```

Example reading entry (replace `[]` when starting the journal):

```yaml
- title: A book title
  author: The author
  notes:
    - date: "2026.12"
      text: A thought or question about the book.
    - quote: A short quotation.
      attribution: The author, book title
```
