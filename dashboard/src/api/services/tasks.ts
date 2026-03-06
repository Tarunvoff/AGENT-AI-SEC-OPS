/**
 * Agent Pipeline Task Service
 * ===========================
 * Calls POST /tasks and GET /tasks/{id} on the AISecOps backend.
 */
import { apiClient } from '../client'
import type { AgentTask } from '@/types'

export const taskService = {
  /** Create a new pipeline task and return the initial (planning) state. */
  async createTask(request: string): Promise<AgentTask> {
    const { data } = await apiClient.post<AgentTask>('/tasks', { request })
    return data
  },

  /** Poll the current state of an existing task. */
  async getTask(taskId: string): Promise<AgentTask> {
    const { data } = await apiClient.get<AgentTask>(`/tasks/${taskId}`)
    return data
  },

  /** List all tasks (newest first). */
  async listTasks(): Promise<AgentTask[]> {
    const { data } = await apiClient.get<AgentTask[]>('/tasks')
    return data
  },
}
