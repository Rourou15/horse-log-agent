# Secret Manager containers for Horse Log Agent.
#
# IMPORTANT: Only the secret *containers* and least-privilege IAM bindings are
# managed in Terraform. Secret *values* (versions) are intentionally omitted so
# credentials never enter Git history or Terraform state. Populate them
# out-of-band, for example:
#   printf '%s' "$VALUE" | gcloud secrets versions add pii-hash-salt \
#     --data-file=- --project=YOUR_PROJECT_ID

locals {
  managed_secrets = {
    "gemini-api-key" = "Optional Gemini Developer API key (unused when authenticating via IAM/ADC)."
    "pii-hash-salt"  = "Salt used to pseudonymize rider identifiers before storage."
    "session-db-url" = "Optional external SQLAlchemy async URL for persistent session storage."
  }
}

resource "google_project_service" "secretmanager" {
  project            = var.project_id
  service            = "secretmanager.googleapis.com"
  disable_on_destroy = false
}

resource "google_secret_manager_secret" "agent_secrets" {
  for_each  = local.managed_secrets
  project   = var.project_id
  secret_id = each.key

  labels = {
    app        = lower(var.project_name)
    managed_by = "terraform"
  }

  annotations = {
    purpose = each.value
  }

  replication {
    auto {}
  }

  depends_on = [google_project_service.secretmanager]
}

# Least-privilege read-only access for the Agent Runtime service identity.
resource "google_secret_manager_secret_iam_member" "runtime_secret_accessor" {
  for_each  = google_secret_manager_secret.agent_secrets
  project   = var.project_id
  secret_id = each.value.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_project_service_identity.vertex_sa.member
}

output "secret_manager_ids" {
  description = "Secret Manager container IDs (populate versions out-of-band; no values stored in state)."
  value       = { for k, s in google_secret_manager_secret.agent_secrets : k => s.id }
}
