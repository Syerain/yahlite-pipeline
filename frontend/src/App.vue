<script setup lang="ts">
import { RouterLink, RouterView } from 'vue-router'
</script>

<template>
  <div class="app-shell">
    <header class="app-header">
      <span class="app-title">人像标注工作台</span>
      <nav class="app-nav" aria-label="主导航">
        <RouterLink to="/workbench" class="nav-link">工作台</RouterLink>
        <RouterLink to="/sort" class="nav-link">机械分拣</RouterLink>
      </nav>
    </header>
    <main class="app-main">
      <RouterView />
    </main>
  </div>
</template>

<style scoped>
.app-shell {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
}

.app-header {
  display: flex;
  align-items: center;
  gap: var(--space-4);
  height: var(--header-height);
  padding: 0 var(--space-3);
  border-bottom: var(--border-width) solid var(--color-border);
  background: var(--color-surface);
}

.app-title {
  font-weight: 600;
}

.app-nav {
  display: flex;
  height: 100%;
}

.nav-link {
  display: inline-flex;
  align-items: center;
  padding: 0 var(--space-2);
  color: var(--color-text);
  transition: var(--transition-hover);
}

.nav-link:hover {
  background: var(--color-surface-hover);
}

.nav-link--active {
  background: var(--color-accent-bg);
  color: var(--color-accent-text);
}

.app-main {
  flex: 1;
  min-height: 0;
}
</style>
