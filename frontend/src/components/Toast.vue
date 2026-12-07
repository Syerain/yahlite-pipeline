<script setup lang="ts">
import type { ToastItem } from '../composables/useToast'

defineProps<{ toasts: ToastItem[] }>()

const emit = defineEmits<{ (e: 'dismiss', id: number): void }>()
</script>

<template>
  <Teleport to="body">
    <div class="toast-stack" aria-live="polite">
      <div
        v-for="toast in toasts"
        :key="toast.id"
        class="toast"
        :class="`toast--${toast.kind}`"
        :role="toast.kind === 'error' ? 'alert' : 'status'"
      >
        <span class="toast-text">{{ toast.text }}</span>
        <button class="toast-close" type="button" aria-label="关闭提示" @click="emit('dismiss', toast.id)">
          ×
        </button>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.toast-stack {
  position: fixed;
  right: var(--space-4);
  bottom: var(--space-4);
  z-index: var(--z-toast);
  display: flex;
  flex-direction: column;
  gap: var(--space-1);
  width: 360px;
  max-width: calc(100vw - var(--space-8));
}

.toast {
  display: flex;
  align-items: flex-start;
  gap: var(--space-2);
  padding: var(--space-2) var(--space-3);
  border: var(--border-width) solid var(--color-border);
  border-left-color: var(--color-border-strong);
  border-radius: var(--radius);
  background: var(--color-surface);
}

.toast--error {
  border-left-color: var(--color-danger);
  background: var(--color-danger-bg);
}

.toast--success {
  border-left-color: var(--color-success);
  background: var(--color-success-bg);
}

.toast--info {
  border-left-color: var(--color-accent);
  background: var(--color-accent-bg);
}

.toast-text {
  flex: 1;
  overflow-wrap: anywhere;
}

.toast-close {
  width: 16px;
  height: 16px;
  padding: 0;
  border: 0;
  border-radius: var(--radius);
  background: transparent;
  line-height: 16px;
}

.toast-close:hover {
  background: var(--color-surface-hover);
}
</style>
