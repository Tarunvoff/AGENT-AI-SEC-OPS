"""
Tenant Manager
Handles multi-tenant configuration, isolation, and resource management.
"""
from __future__ import annotations

import logging
from typing import Dict, Any, Optional, List
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class TenantManager:
    """
    Multi-tenant management system.
    
    Each tenant has:
    - Unique tenant_id
    - Custom threshold override
    - Custom tier mapping
    - Rate limit policy
    - Separate log path
    - Session tracking isolation
    """
    
    def __init__(self, database=None):
        """
        Initialize tenant manager.
        
        Args:
            database: Database instance for persistence
        """
        self.database = database
        self._tenant_cache: Dict[str, Dict[str, Any]] = {}
        self._load_tenants()
    
    def _load_tenants(self):
        """Load all tenants from database into cache."""
        if self.database:
            tenants = self.database.get_all_tenants()
            for tenant in tenants:
                self._tenant_cache[tenant['tenant_id']] = tenant
            logger.info(f"Loaded {len(tenants)} tenants from database")
    
    def create_tenant(
        self,
        tenant_id: str,
        custom_threshold: Optional[float] = None,
        custom_tier_mapping: Optional[Dict[str, Any]] = None,
        rate_limit_policy: Optional[Dict[str, int]] = None,
        log_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Create new tenant.
        
        Args:
            tenant_id: Unique tenant identifier
            custom_threshold: Override fusion threshold (default: None = use system default)
            custom_tier_mapping: Custom tier boundaries
            rate_limit_policy: Rate limiting configuration
            log_path: Custom log file path
        
        Returns:
            Tenant configuration dictionary
        """
        if tenant_id in self._tenant_cache:
            raise ValueError(f"Tenant {tenant_id} already exists")
        
        # Default tier mapping
        default_tier_mapping = {
            "SAFE": {"min": 0.0, "max": 0.3},
            "SUSPICIOUS": {"min": 0.3, "max": 0.6},
            "HIGH": {"min": 0.6, "max": 0.85},
            "CRITICAL": {"min": 0.85, "max": 1.0}
        }
        
        # Default rate limit policy (requests per minute)
        default_rate_limit = {
            "requests_per_minute": 100,
            "burst_allowance": 20,
            "penalty_duration_seconds": 60
        }
        
        # Default log path
        if log_path is None:
            log_path = f"data/tenants/{tenant_id}/security_events.jsonl"
        
        # Create log directory
        log_dir = Path(log_path).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        
        tenant_config = {
            "tenant_id": tenant_id,
            "custom_threshold": custom_threshold,
            "custom_tier_mapping": custom_tier_mapping or default_tier_mapping,
            "rate_limit_policy": rate_limit_policy or default_rate_limit,
            "log_path": log_path,
            "created_at": datetime.utcnow().isoformat(),
            "active": True
        }
        
        # Persist to database
        if self.database:
            self.database.insert_tenant(tenant_config)
        
        # Cache
        self._tenant_cache[tenant_id] = tenant_config
        
        logger.info(f"Created tenant: {tenant_id}")
        return tenant_config
    
    def get_tenant(self, tenant_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve tenant configuration.
        
        Args:
            tenant_id: Tenant identifier
        
        Returns:
            Tenant configuration or None if not found
        """
        return self._tenant_cache.get(tenant_id)
    
    def update_tenant_policy(
        self,
        tenant_id: str,
        custom_threshold: Optional[float] = None,
        custom_tier_mapping: Optional[Dict[str, Any]] = None,
        rate_limit_policy: Optional[Dict[str, int]] = None
    ) -> Dict[str, Any]:
        """
        Update tenant policy configuration.
        
        Args:
            tenant_id: Tenant identifier
            custom_threshold: New threshold
            custom_tier_mapping: New tier mapping
            rate_limit_policy: New rate limit policy
        
        Returns:
            Updated tenant configuration
        """
        tenant = self.get_tenant(tenant_id)
        if not tenant:
            raise ValueError(f"Tenant {tenant_id} not found")
        
        if custom_threshold is not None:
            tenant['custom_threshold'] = custom_threshold
        
        if custom_tier_mapping is not None:
            tenant['custom_tier_mapping'] = custom_tier_mapping
        
        if rate_limit_policy is not None:
            tenant['rate_limit_policy'] = rate_limit_policy
        
        # Persist changes
        if self.database:
            self.database.update_tenant(tenant_id, tenant)
        
        logger.info(f"Updated tenant policy: {tenant_id}")
        return tenant
    
    def list_tenants(self) -> List[Dict[str, Any]]:
        """
        List all tenants.
        
        Returns:
            List of tenant configurations
        """
        return list(self._tenant_cache.values())
    
    def delete_tenant(self, tenant_id: str) -> bool:
        """
        Delete tenant (soft delete - marks as inactive).
        
        Args:
            tenant_id: Tenant identifier
        
        Returns:
            Success status
        """
        tenant = self.get_tenant(tenant_id)
        if not tenant:
            return False
        
        tenant['active'] = False
        
        if self.database:
            self.database.update_tenant(tenant_id, tenant)
        
        logger.info(f"Deactivated tenant: {tenant_id}")
        return True
    
    def get_threshold(self, tenant_id: str, default_threshold: float) -> float:
        """
        Get effective threshold for tenant.
        
        Args:
            tenant_id: Tenant identifier
            default_threshold: System default threshold
        
        Returns:
            Effective threshold (tenant override or system default)
        """
        tenant = self.get_tenant(tenant_id)
        if tenant and tenant.get('custom_threshold') is not None:
            return tenant['custom_threshold']
        return default_threshold
    
    def get_tier_mapping(self, tenant_id: str) -> Dict[str, Any]:
        """
        Get tier mapping for tenant.
        
        Args:
            tenant_id: Tenant identifier
        
        Returns:
            Tier mapping configuration
        """
        tenant = self.get_tenant(tenant_id)
        if tenant:
            return tenant.get('custom_tier_mapping', {})
        
        # Return default if tenant not found
        return {
            "SAFE": {"min": 0.0, "max": 0.3},
            "SUSPICIOUS": {"min": 0.3, "max": 0.6},
            "HIGH": {"min": 0.6, "max": 0.85},
            "CRITICAL": {"min": 0.85, "max": 1.0}
        }
    
    def get_log_path(self, tenant_id: str, default_path: str) -> str:
        """
        Get log file path for tenant.
        
        Args:
            tenant_id: Tenant identifier
            default_path: System default log path
        
        Returns:
            Log file path
        """
        tenant = self.get_tenant(tenant_id)
        if tenant:
            return tenant.get('log_path', default_path)
        return default_path
    
    def check_rate_limit(self, tenant_id: str, current_count: int) -> bool:
        """
        Check if tenant is within rate limit.
        
        Args:
            tenant_id: Tenant identifier
            current_count: Current request count in time window
        
        Returns:
            True if within limit, False if exceeded
        """
        tenant = self.get_tenant(tenant_id)
        if not tenant:
            return True  # Allow if tenant not found
        
        rate_limit = tenant.get('rate_limit_policy', {})
        limit = rate_limit.get('requests_per_minute', float('inf'))
        
        return current_count < limit
