<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import type { MenuItem } from '../types/ui'

const props = defineProps<{ x: number; y: number; items: MenuItem[] }>()

const emit = defineEmits<{ (e: 'select', key: string): void; (e: 'close'): void }>()

const MENU_WIDTH = 152
const ITEM_HEIGHT = 28
const EDGE = 4

const menuEl = ref<HTMLElement | null>(null)

const menuStyle = computed(() => {
  const height = props.items.length * ITEM_HEIGHT + 8
  const left = Math.max(EDGE, Math.min(props.x, window.innerWidth - MENU_WIDTH - EDGE))
  const top = Math.max(EDGE, Math.min(props.y, window.innerHeight - height - EDGE))
  return { left: `${left}px`, top: `${top}px` }
})

function onPointerDown(event: MouseEvent): void {
  if (menuEl.value && !menuEl.value.contains(event.target as Node)) emit('close')
}

function onKeydown(event: KeyboardEvent): void {
  if (event.key === 'Escape') emit('close')
}

onMounted(() => {
  window.addEventListener('mousedown', onPointerDown)
  window.addEventListener('keydown', onKeydown)
})

onBeforeUnmount(() => {
  window.removeEventListener('mousedown', onPointerDown)
  window.removeEventListener('keydown', onKeydown)
})
</script>

<template>
  <Teleport to="body">
    <div ref="menuEl" class="context-menu" role="menu" :style="menuStyle">
      <button
        v-for="item in items"
        :key="item.key"
        class="menu-item"
        :class="{ 'menu-item--danger': item.danger }"
        type="button"
        role="menuitem"
        @click="emit('select', item.key)"
      >
        {{ item.label }}
      </button>
    </div>
  </Teleport>
</template>

<style scoped>
.context-menu {
  position: fixed;
  z-index: var(--z-menu);
  width: var(--menu-width);
  padding: var(--space-1) 0;
  border: var(--border-width) solid var(--color-border-strong);
  border-radius: var(--radius);
  background: var(--color-surface);
}

.menu-item {
  display: block;
  width: 100%;
  height: 28px;
  padding: 0 var(--space-2);
  border: 0;
  background: transparent;
  text-align: left;
  transition: var(--transition-hover);
}

.menu-item:hover {
  background: var(--color-surface-hover);
}

.menu-item--danger {
  color: var(--color-danger);
}
</style>
