// 仅前端使用的界面状态类型

// 组列表内联编辑：重命名或按阈值拆分
export type GroupEdit = {
  id: number
  mode: 'rename' | 'split'
}

// 组操作菜单项
export type MenuItem = {
  key: string
  label: string
  danger?: boolean
}
