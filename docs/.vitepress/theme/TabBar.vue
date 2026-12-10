<script setup>
// The tabs of one result ( a chart, a table ): `tabs` = [ { id, label } ], `v-model` the chosen id. Shown with two tabs or more.
defineProps( { tabs: { type: Array, required: true }, modelValue: { type: String, required: true } } )
defineEmits( [ 'update:modelValue' ] )
</script>

<template>
  <div v-if="tabs.length > 1" class="tab-bar" role="tablist">
    <button v-for="t in tabs" :key="t.id" role="tab" :aria-selected="modelValue === t.id" :class="{ on: modelValue === t.id }" @click="$emit( 'update:modelValue', t.id )">{{ t.label }}</button>
  </div>
</template>

<style scoped>
.tab-bar { display: flex; gap: 2px; margin: 0.8em 0 0.2em; border-bottom: 1px solid var( --vp-c-divider ); }
button { padding: 3px 14px; font-weight: 600; font-size: 0.85em; color: var( --vp-c-text-2 ); border: 1px solid transparent; border-bottom: none; border-radius: 6px 6px 0 0; margin-bottom: -1px; cursor: pointer; }
button:hover { color: var( --vp-c-text-1 ); }
button.on { color: var( --vp-c-brand-1 ); border-color: var( --vp-c-divider ); background: var( --vp-c-bg ); border-bottom: 1px solid var( --vp-c-bg ); }
</style>
