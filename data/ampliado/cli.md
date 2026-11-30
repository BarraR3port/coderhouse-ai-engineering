# Guía de la CLI de Nimbus

## Instalación y perfiles

La CLI `nimbus` se instala con `pip install nimbus-cli` y requiere Python 3.11 o superior. La primera vez se ejecuta `nimbus login`, que abre el navegador para autenticarse con el SSO de la empresa. Los perfiles permiten trabajar con varios entornos: `nimbus --profile staging` usa la configuración guardada en `~/.nimbus/profiles/staging.toml`.

## Comandos principales

Los comandos se agrupan por recurso: `nimbus deploy` para despliegues, `nimbus db` para bases de datos, `nimbus queue` para colas, `nimbus cache` para la caché y `nimbus secret` para secretos. Todos aceptan `--dry-run`, que muestra lo que haría el comando sin aplicar cambios, y `--output json` para usar la salida en scripts.

## Códigos de salida

La CLI termina con código 0 si el comando salió bien, 1 si hubo un error del usuario (argumentos inválidos o recurso inexistente), 2 si falló la autenticación y 3 si la plataforma devolvió un error interno. Los scripts de integración continua deben tratar el código 3 como reintentable y los demás como fallas definitivas.

## Actualizaciones

La CLI revisa una vez por día si hay una versión nueva. Las versiones con cambios incompatibles se anuncian con 60 días de anticipación, y durante ese período la CLI muestra la advertencia `DEPRECATED-COMMAND` cuando se usa un comando que va a cambiar. Para fijar una versión en integración continua se usa `pip install nimbus-cli==<versión>`.
