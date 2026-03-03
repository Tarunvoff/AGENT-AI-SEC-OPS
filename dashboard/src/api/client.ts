import axios from 'axios'

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'
const MOCK_MODE = import.meta.env.VITE_MOCK_MODE === 'true'

export const apiClient = axios.create({
  baseURL: BASE_URL,
  timeout: 120000,
  headers: {
    'Content-Type': 'application/json',
  },
})

// Request interceptor — attach tenant / auth headers if available
apiClient.interceptors.request.use((config) => {
  const tenantId = localStorage.getItem('aisecops_tenant_id')
  if (tenantId) config.headers['X-Tenant-ID'] = tenantId
  return config
})

// Response interceptor — normalise errors
apiClient.interceptors.response.use(
  (res) => res,
  (err) => {
    const message = err.response?.data?.detail || err.response?.data?.message || err.message
    return Promise.reject(new Error(message))
  }
)

export { MOCK_MODE }
