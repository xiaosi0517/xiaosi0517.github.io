---
layout: page
permalink: /life/reading/
title: Reading
description: Ideas worth keeping and questions worth exploring.
images:
  photoswipe: true
---

{% include life_back.liquid %}
{% assign feature = site.data.life_reading | where: "featured", true | first %}
{% if feature %}
<section class="reading-feature" aria-labelledby="reading-feature-title">
  <div class="reading-feature-art">
    <img src="{{ feature.image | relative_url }}" alt="" width="340" height="245">
  </div>
  <div>
    <p class="reading-kicker"><time datetime="{{ feature.datetime | escape }}">{{ feature.date | escape }}</time> · {{ feature.format | escape }}</p>
    <h2 id="reading-feature-title"><a href="{{ feature.url | relative_url }}">{{ feature.title | escape }}</a></h2>
    <p class="reading-feature-subtitle">{{ feature.subtitle | escape }}</p>
    <p lang="zh-Hans">{{ feature.excerpt | escape }}</p>
    <a class="reading-feature-link" href="{{ feature.url | relative_url }}">Read the visual essay <span aria-hidden="true">→</span></a>
  </div>
</section>
{% endif %}

<div class="life-reading">
  {% for book in site.data.life_reading %}
    {% if feature and book.url == feature.url %}{% continue %}{% endif %}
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
