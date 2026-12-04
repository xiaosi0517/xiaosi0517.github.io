---
layout: page
permalink: /life/piano/
title: Piano
description: Beautiful melodies and the science behind them.
images:
  photoswipe: true
---

{% include life_back.liquid %}
<div class="life-entries">
  {% for item in site.data.life_piano %}<article class="life-entry">{% include life_media.liquid item=item %}</article>{% endfor %}
</div>
