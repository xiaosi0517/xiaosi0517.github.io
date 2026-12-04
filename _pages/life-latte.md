---
layout: page
permalink: /life/latte-art/
title: Latte Art
description: A little milk, a little physics, and a lot of fun.
images:
  photoswipe: true
---

{% include life_back.liquid %}
<div class="life-gallery">
  {% for item in site.data.life_latte %}
    <article class="life-gallery-item">{% if item.url %}<a href="{{ item.url | relative_url }}">{% if item.cover %}<img src="{{ item.cover | relative_url }}" alt="{{ item.alt | default: item.title | escape }}" loading="lazy">{% endif %}{{ item.title | default: 'View collection' | escape }}</a>{% else %}{% include life_media.liquid item=item %}{% endif %}</article>
  {% endfor %}
</div>
<p class="life-related"><a href="{{ '/blog/2026/latte-art/' | relative_url }}">Explore the physics of latte art</a></p>
