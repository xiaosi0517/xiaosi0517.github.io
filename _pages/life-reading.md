---
layout: page
permalink: /life/reading/
title: Reading
description: Ideas worth keeping and questions worth exploring.
images:
  photoswipe: true
---

{% include life_back.liquid %}
<div class="life-reading">
  {% for book in site.data.life_reading %}
    <article class="life-entry">
      {% if book.image %}{% include life_image.liquid item=book %}{% endif %}
      {% if book.title %}<h2>{{ book.title | escape }}</h2>{% endif %}
      {% if book.author or book.date %}<p class="life-meta">{{ book.author | escape }}{% if book.author and book.date %} · {% endif %}{{ book.date | escape }}</p>{% endif %}
      {% for note in book.notes %}
        <div class="life-note">{% if note.date %}<p class="life-meta">{{ note.date | escape }}</p>{% endif %}{% if note.text %}{{ note.text | markdownify }}{% endif %}{% if note.quote %}<blockquote><p>{{ note.quote | escape }}</p>{% if note.attribution %}<cite>{{ note.attribution | escape }}</cite>{% endif %}</blockquote>{% endif %}{% if note.related_url %}<p><a href="{{ note.related_url | relative_url }}">{{ note.related_label | default: 'Related blog post' | escape }}</a></p>{% endif %}</div>
      {% endfor %}
    </article>
  {% endfor %}
</div>
