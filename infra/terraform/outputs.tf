output "public_ip" {
  value = azurerm_public_ip.pip.ip_address
}

output "ssh_command" {
  value = "ssh ${var.admin_username}@${azurerm_public_ip.pip.ip_address}"
}

output "urls" {
  value = {
    api    = "http://${azurerm_public_ip.pip.ip_address}:8080/docs"
    ui     = "http://${azurerm_public_ip.pip.ip_address}:8501"
    mlflow = "http://${azurerm_public_ip.pip.ip_address}:5000"
  }
}
