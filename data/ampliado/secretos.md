# Gestión de secretos en Nimbus

## Nimbus Vault

Las contraseñas, claves de API y certificados se guardan en Nimbus Vault, nunca en el código ni en variables definidas en el repositorio. Cada servicio lee sus secretos al arrancar desde la ruta `vault://<equipo>/<servicio>/<secreto>` y solo tiene permiso de lectura sobre su propia ruta.

## Rotación

Las credenciales de bases de datos se rotan automáticamente cada 30 días. Las claves de API de proveedores externos se rotan cada 90 días; el equipo dueño recibe un aviso 15 días antes del vencimiento. Si un secreto se filtra, se rota de inmediato con `nimbus secret rotate <ruta>` y se abre un incidente de seguridad de severidad SEV2 como mínimo.

## Escaneo de repositorios

Todos los repositorios pasan por un escáner de secretos en cada push. Si detecta una clave con formato conocido, por ejemplo una que empiece con `nmb_live_`, bloquea el push con el error `SECRET-DETECTED` y avisa al equipo de seguridad. Una clave que llegó a un commit se considera filtrada aunque el commit se borre después.

## Cifrado

Los datos se cifran en reposo con AES-256 y en tránsito con TLS 1.3. Las claves maestras de cifrado viven en un módulo de seguridad de hardware (HSM) y ningún empleado tiene acceso directo a ellas. Los datos personales sensibles, como documentos de identidad, se cifran además a nivel de campo antes de guardarse.
