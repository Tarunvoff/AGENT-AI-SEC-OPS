"""
Metrics Engine
Parse security logs and compute observability metrics.
"""
from __future__ import annotations

import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta, timezone
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

logger = logging.getLogger(__name__)


class MetricsEngine:
    """
    Parse security event logs and compute metrics.
    
    Metrics:
    - Threat rate per hour
    - Tier distribution
    - Escalation frequency
    - Average fusion score
    - Block rate percentage
    - Session risk progression
    - Per-tenant comparisons
    """
    
    def __init__(self, default_log_path: str = "data/security_events.jsonl"):
        """
        Initialize metrics engine.
        
        Args:
            default_log_path: Default log file path
        """
        self.default_log_path = default_log_path
    
    def _parse_log_file(self, log_path: str, hours: int = 24) -> List[Dict[str, Any]]:
        """
        Parse JSONL log file.
        
        Args:
            log_path: Path to log file
            hours: Only include events from last N hours
        
        Returns:
            List of parsed events
        """
        if not Path(log_path).exists():
            logger.warning(f"Log file not found: {log_path}")
            return []
        
        cutoff_time = datetime.now(timezone.utc) - timedelta(hours=hours)
        events = []
        
        try:
            with open(log_path, 'r') as f:
                for line in f:
                    if line.strip():
                        event = json.loads(line)
                        
                        # Parse timestamp
                        timestamp_str = event.get('timestamp', '')
                        try:
                            event_time = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                            if event_time.tzinfo is None:
                                event_time = event_time.replace(tzinfo=timezone.utc)
                            if event_time >= cutoff_time:
                                events.append(event)
                        except Exception:
                            # Include if timestamp parsing fails
                            events.append(event)
        
        except Exception as e:
            logger.error(f"Error parsing log file {log_path}: {e}")
        
        return events
    
    def get_summary(self, log_path: Optional[str] = None, hours: int = 24) -> Dict[str, Any]:
        """
        Get metrics summary.
        
        Args:
            log_path: Log file path (uses default if None)
            hours: Time window in hours
        
        Returns:
            Summary metrics
        """
        log_path = log_path or self.default_log_path
        events = self._parse_log_file(log_path, hours)
        
        if not events:
            return {
                "total_events": 0,
                "time_window_hours": hours,
                "log_path": log_path
            }
        
        # Extract metrics
        total_events = len(events)
        fusion_scores = [e.get('fusion_score', 0) for e in events]
        tiers = [e.get('tier', 'UNKNOWN') for e in events]
        actions = [e.get('recommended_action', 'UNKNOWN') for e in events]
        threat_levels = [e.get('threat_level', 'benign') for e in events]
        escalations = [e.get('escalation_detected', False) for e in events]
        
        # Tier distribution
        tier_dist = Counter(tiers)
        tier_percentages = {
            tier: round(count / total_events * 100, 2)
            for tier, count in tier_dist.items()
        }
        
        # Action distribution
        action_dist = Counter(actions)
        
        # Threat rate
        malicious_count = threat_levels.count('malicious')
        threat_rate = round(malicious_count / total_events * 100, 2) if total_events > 0 else 0
        
        # Block rate
        block_count = actions.count('BLOCK')
        block_rate = round(block_count / total_events * 100, 2) if total_events > 0 else 0
        
        # Escalation metrics
        escalation_count = sum(escalations)
        escalation_rate = round(escalation_count / total_events * 100, 2) if total_events > 0 else 0
        
        # Score statistics
        avg_score = round(np.mean(fusion_scores), 4) if fusion_scores else 0
        max_score = round(np.max(fusion_scores), 4) if fusion_scores else 0
        min_score = round(np.min(fusion_scores), 4) if fusion_scores else 0
        median_score = round(np.median(fusion_scores), 4) if fusion_scores else 0
        
        # Requests per hour
        requests_per_hour = round(total_events / hours, 2)
        
        return {
            "total_events": total_events,
            "time_window_hours": hours,
            "log_path": log_path,
            "requests_per_hour": requests_per_hour,
            "threat_rate_percent": threat_rate,
            "block_rate_percent": block_rate,
            "escalation_count": escalation_count,
            "escalation_rate_percent": escalation_rate,
            "tier_distribution": dict(tier_dist),
            "tier_percentages": tier_percentages,
            "action_distribution": dict(action_dist),
            "fusion_score_stats": {
                "mean": avg_score,
                "median": median_score,
                "min": min_score,
                "max": max_score,
                "std": round(np.std(fusion_scores), 4) if fusion_scores else 0
            }
        }
    
    def get_trends(
        self,
        log_path: Optional[str] = None,
        hours: int = 24,
        bucket_hours: int = 1
    ) -> Dict[str, Any]:
        """
        Get time-series trends.
        
        Args:
            log_path: Log file path
            hours: Total time window
            bucket_hours: Bucket size for aggregation
        
        Returns:
            Time-series metrics
        """
        log_path = log_path or self.default_log_path
        events = self._parse_log_file(log_path, hours)
        
        if not events:
            return {"buckets": [], "time_window_hours": hours}
        
        # Create time buckets
        cutoff_time = datetime.now(timezone.utc) - timedelta(hours=hours)
        bucket_delta = timedelta(hours=bucket_hours)
        
        def _parse_ts(ts_str: str):
            """Parse timestamp to timezone-aware datetime, or None on failure."""
            try:
                dt = datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except Exception:
                return None
        
        buckets = []
        current_time = cutoff_time
        
        while current_time < datetime.now(timezone.utc):
            bucket_end = current_time + bucket_delta
            
            # Filter events in this bucket (handle both aware and naive timestamps)
            bucket_events = [
                e for e in events
                if (ts := _parse_ts(e.get('timestamp', ''))) is not None
                and current_time <= ts < bucket_end
            ]
            
            if bucket_events:
                scores = [e.get('fusion_score', 0) for e in bucket_events]
                malicious = sum(1 for e in bucket_events if e.get('threat_level') == 'malicious')
                blocked = sum(1 for e in bucket_events if e.get('recommended_action') == 'BLOCK')
                
                buckets.append({
                    "timestamp": current_time.isoformat(),
                    "count": len(bucket_events),
                    "avg_fusion_score": round(np.mean(scores), 4),
                    "malicious_count": malicious,
                    "blocked_count": blocked,
                    "threat_rate": round(malicious / len(bucket_events) * 100, 2)
                })
            
            current_time = bucket_end
        
        return {
            "buckets": buckets,
            "time_window_hours": hours,
            "bucket_size_hours": bucket_hours
        }
    
    def get_heatmap(
        self,
        log_path: Optional[str] = None,
        hours: int = 168  # 1 week
    ) -> Dict[str, Any]:
        """
        Get heatmap data (hour of day vs day of week).
        
        Args:
            log_path: Log file path
            hours: Time window
        
        Returns:
            Heatmap matrix
        """
        log_path = log_path or self.default_log_path
        events = self._parse_log_file(log_path, hours)
        
        if not events:
            return {"heatmap": [], "hours": hours}
        
        # Initialize 24x7 matrix (hour x day)
        heatmap = [[0 for _ in range(7)] for _ in range(24)]
        
        for event in events:
            try:
                timestamp_str = event.get('timestamp', '')
                dt = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                hour = dt.hour
                day = dt.weekday()  # 0=Monday, 6=Sunday
                heatmap[hour][day] += 1
            except Exception:
                continue
        
        return {
            "heatmap": heatmap,
            "hours_of_day": list(range(24)),
            "days_of_week": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        }
    
    def get_session_progression(
        self,
        log_path: Optional[str] = None,
        session_id: Optional[str] = None,
        hours: int = 24
    ) -> Dict[str, Any]:
        """
        Get session risk progression.
        
        Args:
            log_path: Log file path
            session_id: Specific session to analyze (None = all)
            hours: Time window
        
        Returns:
            Session progression metrics
        """
        log_path = log_path or self.default_log_path
        events = self._parse_log_file(log_path, hours)
        
        # Group by session
        sessions = defaultdict(list)
        for event in events:
            sid = event.get('session_id')
            if sid:
                if session_id is None or sid == session_id:
                    sessions[sid].append(event)
        
        session_data = []
        for sid, session_events in sessions.items():
            # Sort by timestamp
            session_events.sort(key=lambda e: e.get('timestamp', ''))
            
            scores = [e.get('fusion_score', 0) for e in session_events]
            rolling_scores = [e.get('rolling_score', 0) for e in session_events]
            
            escalation_detected = any(e.get('escalation_detected', False) for e in session_events)
            max_tier = self._get_max_tier([e.get('tier', 'SAFE') for e in session_events])
            
            session_data.append({
                "session_id": sid,
                "event_count": len(session_events),
                "scores": scores,
                "rolling_scores": rolling_scores,
                "escalation_detected": escalation_detected,
                "max_tier": max_tier,
                "final_action": session_events[-1].get('recommended_action') if session_events else None
            })
        
        return {
            "session_count": len(session_data),
            "sessions": session_data[:100]  # Limit to 100 sessions
        }
    
    def _get_max_tier(self, tiers: List[str]) -> str:
        """Get highest severity tier from list."""
        tier_order = ["SAFE", "SUSPICIOUS", "HIGH", "CRITICAL"]
        max_idx = 0
        for tier in tiers:
            if tier in tier_order:
                max_idx = max(max_idx, tier_order.index(tier))
        return tier_order[max_idx] if max_idx < len(tier_order) else "SAFE"
    
    def get_tenant_comparison(
        self,
        tenant_ids: List[str],
        tenant_manager,
        hours: int = 24
    ) -> Dict[str, Any]:
        """
        Compare metrics across tenants.
        
        Args:
            tenant_ids: List of tenant IDs to compare
            tenant_manager: TenantManager instance
            hours: Time window
        
        Returns:
            Comparison metrics
        """
        tenant_metrics = []
        
        for tenant_id in tenant_ids:
            tenant = tenant_manager.get_tenant(tenant_id)
            if not tenant:
                continue
            
            log_path = tenant.get('log_path', self.default_log_path)
            summary = self.get_summary(log_path, hours)
            
            tenant_metrics.append({
                "tenant_id": tenant_id,
                "total_events": summary.get('total_events', 0),
                "threat_rate": summary.get('threat_rate_percent', 0),
                "block_rate": summary.get('block_rate_percent', 0),
                "escalation_rate": summary.get('escalation_rate_percent', 0),
                "avg_fusion_score": summary.get('fusion_score_stats', {}).get('mean', 0),
                "custom_threshold": tenant.get('custom_threshold')
            })
        
        return {
            "tenant_count": len(tenant_metrics),
            "tenants": tenant_metrics,
            "time_window_hours": hours
        }
