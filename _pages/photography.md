---
layout: page
permalink: /photography/
title: Photography
description: A collection of my photography work.
images:
  photoswipe: true
---

{% include life_back.liquid %}

<div class="photo-gallery">
  <div class="photo-card photo-video-card">
    <video class="photo-video" controls playsinline preload="metadata" aria-label="Photography video">
      <source src="{{ '/assets/video/photography/photography-video.m4v' | relative_url }}" type="video/mp4">
      Your browser does not support video playback.
    </video>
    <p class="photo-caption">A Symphony of Sky and Sea, Highway 1 <span class="photo-date">· 2026.11.17</span></p>
  </div>
  {% for pair in site.data.highway1_photos %}
    <div class="photo-pair">
      {% for photo in pair.photos %}
        <figure class="photo-pair-item">
          <div class="photo-frame pswp-gallery">
            <a href="{{ photo.image | prepend: '/assets/img/photography/' | relative_url }}" data-pswp-width="{{ photo.width }}" data-pswp-height="{{ photo.height }}" target="_blank" rel="noopener" aria-label="Enlarge {{ photo.alt | escape }}"><img class="photo-image" src="{{ photo.image | prepend: '/assets/img/photography/' | relative_url }}" alt="{{ photo.alt | escape }}" loading="lazy" decoding="async"></a>
          </div>
          <figcaption class="photo-caption">{{ photo.title | default: "Highway 1, near Alila" | escape }} <span class="photo-date">· {{ photo.date | default: "2026.11.17" }}</span></figcaption>
        </figure>
      {% endfor %}
    </div>
  {% endfor %}
  {% for item in site.data.life_photography_extra %}
    <article class="life-extra-item">
      {% if item.url %}<a href="{{ item.url | relative_url }}">{% if item.cover %}<img src="{{ item.cover | relative_url }}" alt="{{ item.alt | default: item.title | escape }}" loading="lazy">{% endif %}{{ item.title | default: 'View collection' | escape }}</a>{% else %}{% include life_media.liquid item=item %}{% endif %}
    </article>
  {% endfor %}
  {% for photo in site.data.photos %}
    <div class="photo-card">
      <div class="photo-frame pswp-gallery">
        <a href="{{ photo.image | prepend: '/assets/img/photography/' | relative_url }}" data-pswp-width="{{ photo.width }}" data-pswp-height="{{ photo.height }}" target="_blank" rel="noopener" aria-label="Enlarge {{ photo.location | escape }} photo"><img
          src="/assets/img/photography/{{ photo.image }}"
          alt="{{ photo.location }}"
          class="photo-image{% if photo.type == 'wallpaper' %} photo-wallpaper{% endif %}"
          loading="lazy" decoding="async"
        ></a>
      </div>

      <p class="photo-caption">
        {{ photo.location }} <span class="photo-date">· {{ photo.date }}</span><br>
        {{ photo.caption }}
        {% if photo.caption_en %}
          <br><span class="photo-caption-en">{{ photo.caption_en }}</span>
        {% endif %}
      </p>
    </div>
  {% endfor %}
</div>
