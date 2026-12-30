variable "alert_email" {
  description = "Where failure and budget alerts go."
  type        = string
}

variable "region" {
  type    = string
  default = "eu-central-1"
}

variable "name" {
  description = "Prefix for every resource."
  type        = string
  default     = "cirrus"
}

variable "cpu_architecture" {
  description = "Must match the image: ARM64 if built on Apple silicon, else X86_64."
  type        = string
  default     = "ARM64"
  validation {
    condition     = contains(["ARM64", "X86_64"], var.cpu_architecture)
    error_message = "Use ARM64 or X86_64."
  }
}

variable "monthly_budget_usd" {
  type    = string
  default = "10"
}
