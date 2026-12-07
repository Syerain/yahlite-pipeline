import { ref } from 'vue'

export type ToastKind = 'error' | 'success' | 'info'

export type ToastItem = {
  id: number
  kind: ToastKind
  text: string
}

let nextId = 1

// 错误提示常驻直到手动关闭，其余提示 4 秒后自动消失
export function useToast() {
  const toasts = ref<ToastItem[]>([])

  function push(kind: ToastKind, text: string): number {
    const id = nextId
    nextId += 1
    toasts.value = [...toasts.value, { id, kind, text }]
    if (kind !== 'error') {
      window.setTimeout(() => dismiss(id), 4000)
    }
    return id
  }

  function dismiss(id: number): void {
    toasts.value = toasts.value.filter((item) => item.id !== id)
  }

  function error(text: string): number {
    return push('error', text)
  }

  function success(text: string): number {
    return push('success', text)
  }

  function info(text: string): number {
    return push('info', text)
  }

  return { toasts, push, dismiss, error, success, info }
}
