import PhotoSwipeLightbox from "https://cdn.jsdelivr.net/npm/photoswipe@5.4.4/dist/photoswipe-lightbox.esm.min.js";
import PhotoSwipe from "https://cdn.jsdelivr.net/npm/photoswipe@5.4.4/dist/photoswipe.esm.min.js";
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
