variable "subscription_id" {
  description = "ID de la souscription Azure (az account show --query id -o tsv)"
  type        = string
}

variable "prefix" {
  type    = string
  default = "plant-mlops"
}

variable "location" {
  description = "Region Azure (Azure for Students limite parfois les regions autorisees)"
  type        = string
  default     = "francecentral"
}

variable "vm_size" {
  description = "B2s = 2 vCPU / 4 Go. Passer en Standard_B2ms (8 Go) si 3 replicas d'API manquent de RAM"
  type        = string
  default     = "Standard_B2s"
}

variable "admin_username" {
  type    = string
  default = "azureuser"
}

variable "ssh_public_key_path" {
  type    = string
  default = "~/.ssh/id_ed25519.pub"
}

variable "allowed_ip" {
  description = "Ton IP publique en CIDR (ex. 1.2.3.4/32) pour MLflow (port 5000)"
  type        = string
}

variable "ssh_source" {
  description = "Source autorisee pour SSH. '*' = partout (necessaire pour les runners GitHub Actions), auth par cle uniquement"
  type        = string
  default     = "*"
}
