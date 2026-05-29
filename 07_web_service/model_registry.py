"""
model_registry.py
=================
Manages model versions on the local filesystem.
In production, replace filesystem paths with S3/GCS URIs.

Directory structure:
  model_registry/
  ├── v1.0.0/
  │   ├── kmeans_model.pkl
  │   ├── rfm_scaler.pkl
  │   └── metadata.json
  ├── v1.1.0/
  │   └── ...
  └── registry.json    ← index of all versions + current/shadow/canary

metadata.json schema:
  {
    "version":        "v1.0.0",
    "created_at":     "2024-01-15T09:00:00Z",
    "trained_on":     "2024-01-14",
    "n_customers":    3413,
    "K":              4,
    "features":       ["Recency_log","Frequency_log","Monetary_log"],
    "inertia":        1710.93,
    "silhouette":     0.4892,
    "status":         "production",   # production|shadow|canary|archived
    "promoted_at":    "2024-01-15T12:00:00Z",
    "promoted_by":    "pipeline",
    "segment_dist":   {"Champions":0.31,"Loyal":0.26,...},
    "notes":          "Monthly retrain Jan 2024"
  }
"""

import os
import json
import pickle
import shutil
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List

from config_loader import get_config


class ModelRegistryError(Exception):
    """Raised for any model registry operation failure."""
    pass


class ModelRegistry:
    """
    Manages versioned model artefacts.

    Supports:
    - Saving a new model version
    - Loading a model by version tag
    - Promoting a version to production / shadow / canary
    - Rolling back to the previous production version
    - Listing all versions with metadata
    - Canary traffic routing (customer-stable hash)
    """

    REGISTRY_FILE = 'registry.json'
    MODEL_FILE    = 'kmeans_model.pkl'
    SCALER_FILE   = 'rfm_scaler.pkl'
    METADATA_FILE = 'metadata.json'
    VALID_STATUSES= {'production','shadow','canary','archived','candidate'}

    def __init__(self):
        cfg = get_config()
        self.base_path = Path(cfg.model.get('registry_path',
                                             './model_registry'))
        self.base_path.mkdir(parents=True, exist_ok=True)
        self._ensure_registry_file()

    # ── REGISTRY INDEX ─────────────────────────────────────────────────

    def _registry_path(self) -> Path:
        return self.base_path / self.REGISTRY_FILE

    def _ensure_registry_file(self):
        """Create registry.json if it does not exist."""
        if not self._registry_path().exists():
            self._write_registry({
                'current_version': None,
                'shadow_version':  None,
                'canary_version':  None,
                'canary_pct':      0,
                'versions':        {}
            })

    def _read_registry(self) -> dict:
        with open(self._registry_path()) as f:
            return json.load(f)

    def _write_registry(self, data: dict):
        with open(self._registry_path(), 'w') as f:
            json.dump(data, f, indent=2, default=str)

    # ── VERSION DIRECTORY ──────────────────────────────────────────────

    def _version_dir(self, version: str) -> Path:
        return self.base_path / version

    def _version_exists(self, version: str) -> bool:
        return (self._version_dir(version) / self.METADATA_FILE).exists()

    # ── SAVE NEW VERSION ───────────────────────────────────────────────

    def save_version(self,
                     version: str,
                     model,
                     scaler,
                     metadata: dict) -> Path:
        """
        Save a new model version to the registry.

        Parameters
        ----------
        version  : version string, e.g. "v1.1.0"
        model    : fitted KMeans (or MiniBatchKMeans) object
        scaler   : fitted StandardScaler object
        metadata : dict with training stats (K, inertia, silhouette, etc.)

        Returns the version directory path.

        Assumption : versions are immutable once saved.
                     To update a version, save a new one.
        Tradeoff   : immutability prevents accidental overwrites but
                     means you cannot patch metadata in place.
        """
        if self._version_exists(version):
            raise ModelRegistryError(
                f"Version {version} already exists. "
                f"Versions are immutable. Create a new version instead."
            )

        vdir = self._version_dir(version)
        vdir.mkdir(parents=True, exist_ok=True)

        # Save model artefacts
        with open(vdir / self.MODEL_FILE,  'wb') as f:
            pickle.dump(model,  f)
        with open(vdir / self.SCALER_FILE, 'wb') as f:
            pickle.dump(scaler, f)

        # Enrich metadata
        meta = {
            'version'   : version,
            'created_at': datetime.now(timezone.utc).isoformat(),
            'status'    : 'candidate',
            **metadata
        }
        with open(vdir / self.METADATA_FILE, 'w') as f:
            json.dump(meta, f, indent=2, default=str)

        # Register in index
        reg = self._read_registry()
        reg['versions'][version] = {
            'status'    : 'candidate',
            'created_at': meta['created_at'],
        }
        self._write_registry(reg)

        print(f"[registry] Saved version {version} → {vdir}")
        return vdir

    # ── LOAD VERSION ───────────────────────────────────────────────────

    def load_version(self, version: str) -> dict:
        """
        Load model and scaler for a specific version.

        Returns dict with keys: model, scaler, metadata, version.

        Assumption : Model is loaded entirely into memory at startup.
                     Not streamed. Acceptable for K-Means (< 1 MB).
        Tradeoff   : For large models (neural networks, large forests)
                     consider lazy loading or memory-mapped files.
        """
        if not self._version_exists(version):
            raise ModelRegistryError(f"Version {version} not found in registry.")

        vdir = self._version_dir(version)

        with open(vdir / self.MODEL_FILE,  'rb') as f:
            model  = pickle.load(f)
        with open(vdir / self.SCALER_FILE, 'rb') as f:
            scaler = pickle.load(f)
        with open(vdir / self.METADATA_FILE) as f:
            meta   = json.load(f)

        print(f"[registry] Loaded version {version}")
        return {'model': model, 'scaler': scaler,
                'metadata': meta, 'version': version}

    def load_current(self) -> dict:
        """Load the current production model."""
        reg = self._read_registry()
        ver = reg.get('current_version')
        if not ver:
            raise ModelRegistryError(
                "No current production version set. "
                "Run promote_to_production() first."
            )
        return self.load_version(ver)

    # ── PROMOTION WORKFLOW ─────────────────────────────────────────────

    def promote_to_shadow(self, version: str):
        """
        Promote a version to shadow mode.

        Shadow = receives all traffic, predictions are logged
        but NOT returned to callers. Zero risk to customers.
        Used to validate a new model before any live traffic.

        Assumption : Only one shadow version at a time.
        """
        self._assert_version_exists(version)
        reg = self._read_registry()
        reg['shadow_version'] = version
        self._update_version_status(reg, version, 'shadow')
        self._write_registry(reg)
        print(f"[registry] {version} promoted to SHADOW mode")

    def promote_to_canary(self, version: str, percentage: int = 5):
        """
        Promote a version to canary.

        Canary = receives {percentage}% of live traffic.
        Customer-stable routing via hash(customer_id) % 100.
        Gradual ramp: 5 → 20 → 50 → 100.

        Assumption : canary + current always sum to 100% of traffic.
        Tradeoff   : canary customers see different segments than
                     control customers. Document this in experiment log.

        Parameters
        ----------
        percentage : int in [1, 50]. Above 50 use promote_to_production.
        """
        if not 1 <= percentage <= 50:
            raise ModelRegistryError(
                "Canary percentage must be 1-50. "
                "For > 50% traffic, use promote_to_production()."
            )
        self._assert_version_exists(version)
        reg = self._read_registry()
        reg['canary_version'] = version
        reg['canary_pct']     = percentage
        self._update_version_status(reg, version, 'canary')
        self._write_registry(reg)
        print(f"[registry] {version} promoted to CANARY "
              f"({percentage}% traffic)")

    def promote_to_production(self, version: str):
        """
        Promote a version to 100% production traffic.

        Steps:
          1. Previous production version → archived
          2. New version → production
          3. Clear shadow and canary (experiment is over)

        This is the final step in the promotion workflow:
          candidate → shadow → canary (5%) → canary (20%)
                   → canary (50%) → production

        Assumption : Promotion is atomic from registry perspective.
                     In production, update load balancer weights
                     simultaneously with this registry change.
        """
        self._assert_version_exists(version)
        reg = self._read_registry()

        # Archive the current production version
        old_version = reg.get('current_version')
        if old_version and old_version != version:
            self._update_version_status(reg, old_version, 'archived')
            print(f"[registry] {old_version} archived")

        # Promote new version
        reg['current_version'] = version
        reg['shadow_version']  = None
        reg['canary_version']  = None
        reg['canary_pct']      = 0
        self._update_version_status(reg, version, 'production')
        self._write_registry(reg)
        print(f"[registry] {version} promoted to PRODUCTION")

    def rollback(self):
        """
        Roll back to the most recently archived version.

        Used when production model behaves unexpectedly.
        Should take < 30 seconds in a running system
        (load balancer update + registry update).

        Tradeoff : Rollback restores the previous model but does NOT
                   undo any marketing actions already taken based on
                   the bad model's predictions.
        """
        reg      = self._read_registry()
        archived = [v for v, meta in reg['versions'].items()
                    if meta['status'] == 'archived']
        if not archived:
            raise ModelRegistryError("No archived version to roll back to.")

        # Most recently archived
        archived.sort(key=lambda v: reg['versions'][v].get('created_at',''),
                      reverse=True)
        rollback_to = archived[0]

        current = reg.get('current_version')
        if current:
            self._update_version_status(reg, current, 'archived')

        reg['current_version'] = rollback_to
        reg['shadow_version']  = None
        reg['canary_version']  = None
        reg['canary_pct']      = 0
        self._update_version_status(reg, rollback_to, 'production')
        self._write_registry(reg)
        print(f"[registry] Rolled back to {rollback_to}")
        return rollback_to

    # ── TRAFFIC ROUTING ────────────────────────────────────────────────

    def get_version_for_customer(self, customer_id: str) -> str:
        """
        Determine which model version to use for a given customer.

        Routing logic (in priority order):
          1. If canary enabled AND hash(customer_id) < canary_pct
             → use canary version
          2. Otherwise → use production version

        Customer-stable hash ensures:
          - Same customer always gets same version
          - No shared state between pods needed
          - Purely deterministic from customer_id

        Formula:
          bucket = int(md5(customer_id).hexdigest(), 16) % 100
          if bucket < canary_pct → canary
          else                   → production
        """
        reg = self._read_registry()

        canary_ver = reg.get('canary_version')
        canary_pct = reg.get('canary_pct', 0)

        if canary_ver and canary_pct > 0:
            h      = int(hashlib.md5(
                str(customer_id).encode()).hexdigest(), 16)
            bucket = h % 100
            if bucket < canary_pct:
                return canary_ver

        current = reg.get('current_version')
        if not current:
            raise ModelRegistryError("No production version available.")
        return current

    def get_shadow_version(self) -> Optional[str]:
        """Return current shadow version or None."""
        return self._read_registry().get('shadow_version')

    # ── LISTING AND METADATA ───────────────────────────────────────────

    def list_versions(self) -> List[dict]:
        """
        List all versions with metadata.
        Returns list sorted by creation date (newest first).
        """
        reg      = self._read_registry()
        versions = []
        for ver, info in reg.get('versions', {}).items():
            meta_path = self._version_dir(ver) / self.METADATA_FILE
            if meta_path.exists():
                with open(meta_path) as f:
                    meta = json.load(f)
                versions.append(meta)
        versions.sort(
            key=lambda x: x.get('created_at', ''), reverse=True
        )
        return versions

    def get_current_status(self) -> dict:
        """Return current registry state: production, shadow, canary."""
        reg = self._read_registry()
        return {
            'production': reg.get('current_version'),
            'shadow':     reg.get('shadow_version'),
            'canary':     reg.get('canary_version'),
            'canary_pct': reg.get('canary_pct', 0),
        }

    # ── HELPERS ────────────────────────────────────────────────────────

    def _assert_version_exists(self, version: str):
        if not self._version_exists(version):
            raise ModelRegistryError(
                f"Version '{version}' not found. "
                f"Available: {list(self._read_registry()['versions'].keys())}"
            )

    def _update_version_status(self, reg: dict,
                                version: str, status: str):
        if version and version in reg.get('versions', {}):
            reg['versions'][version]['status'] = status
            reg['versions'][version]['promoted_at'] = (
                datetime.now(timezone.utc).isoformat()
            )
        # Also update the metadata.json file
        meta_path = self._version_dir(version) / self.METADATA_FILE
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            meta['status']      = status
            meta['promoted_at'] = datetime.now(timezone.utc).isoformat()
            with open(meta_path, 'w') as f:
                json.dump(meta, f, indent=2, default=str)
