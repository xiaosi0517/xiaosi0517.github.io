---
layout: page
permalink: /life/
title: Little Wonders
nav_title: Life
description: Things I love, moments I capture, and ideas I explore.
nav: true
nav_order: 5
---

<div class="life-sections">
  {% for section in site.data.life_sections %}
    <a class="life-section" href="{{ section.url | relative_url }}">
      {% if section.cover %}<img src="{{ section.cover | relative_url }}" alt="{{ section.alt | escape }}" loading="lazy" decoding="async">{% endif %}
      <div class="life-section-copy"><h2>{{ section.title | escape }}</h2><p>{{ section.description | escape }}</p></div>
    </a>
  {% endfor %}
</div>
