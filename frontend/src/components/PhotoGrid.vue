<script setup lang="ts">
import PhotoCard from './PhotoCard.vue'
import type { Photo } from '../api/types'

defineProps<{ photos: Photo[]; selected: ReadonlySet<string> }>()

const emit = defineEmits<{
  (e: 'select', payload: { index: number; event: MouseEvent }): void
  (e: 'preview', index: number): void
  (e: 'clear'): void
}>()
</script>

<template>
  <div class="photo-grid" @click.self="emit('clear')">
    <PhotoCard
      v-for="(photo, index) in photos"
      :key="photo.uid"
      :photo="photo"
      :selected="selected.has(photo.uid)"
      @select="emit('select', { index, event: $event })"
      @preview="emit('preview', index)"
    />
  </div>
</template>

<style scoped>
.photo-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, var(--card-width));
  align-content: start;
  gap: var(--space-1);
  min-height: 100%;
  padding: var(--space-2);
}
</style>
