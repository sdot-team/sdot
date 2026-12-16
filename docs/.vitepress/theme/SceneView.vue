<script setup>
// A figure one can touch: a view of `sviz` ( a directory of `public/`, written by the script of the page ), and the link that opens it alone.
import { withBase } from 'vitepress'

defineProps( {
  src:       { type: String, required: true },      // '/guide/visualizer-plan.view'
  title:     { type: String, required: true },
  height:    { type: String, default: '60vh' },
  minHeight: { type: String, default: '380px' },
  ratio:     { type: String, default: '' },        // '4 / 3': instead of a height, at most three quarters of the screen
} )
</script>

<template>
  <iframe :src="withBase( src + '/index.html' )" :title="title" loading="lazy" allowfullscreen class="scene-view" :style="ratio ? { aspectRatio: ratio, maxHeight: '75vh' } : { height, minHeight }"></iframe>
  <p class="scene-view-link"><a :href="withBase( src + '/index.html' )" target="_blank">Open in a separate page ↗</a></p>
</template>

<style>
.scene-view { width: 100%; border: 0; display: block; margin: 1.5rem 0 0.5rem; }
.vp-doc .scene-view-link { text-align: right; margin: 0; }
</style>
