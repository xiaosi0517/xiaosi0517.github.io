---
permalink: /assets/js/photoswipe-setup.js
---
import PhotoSwipeLightbox from "{{ site.third_party_libraries.photoswipe-lightbox.url.js }}";
import PhotoSwipe from "{{ site.third_party_libraries.photoswipe.url.js }}";
const photoswipe = new PhotoSwipeLightbox({
  gallery: ".pswp-gallery",
  children: "a",
  pswpModule: PhotoSwipe,
});
// Images may omit explicit dimensions in content files; use the loaded image's size.
photoswipe.addFilter("itemData", (itemData) => {
  const image = itemData.element?.querySelector("img");
  if (image && (!itemData.width || !itemData.height)) {
    itemData.width = image.naturalWidth;
    itemData.height = image.naturalHeight;
  }
  return itemData;
});
photoswipe.init();
