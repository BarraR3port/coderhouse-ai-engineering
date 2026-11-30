# Redes, dominios y certificados en Nimbus

## Dominios internos y públicos

Los servicios se comunican entre sí usando dominios internos con el formato `<servicio>.svc.nimbus.internal`, que solo resuelven dentro de la red privada. Los dominios públicos se gestionan con `nimbus dns`, y todo registro nuevo bajo `nimbus.app` requiere un pull request al repositorio `dns-config` aprobado por el equipo de redes.

## Certificados TLS

Los certificados de los dominios públicos se emiten y renuevan automáticamente con Let's Encrypt 30 días antes de vencer. Si una renovación falla tres veces seguidas, se dispara la alerta `TLS-RENEWAL-FAILED` con 20 días de margen para resolverlo. Los certificados internos los emite la autoridad certificante privada de Nimbus y duran 72 horas.

## Balanceadores y tiempos de espera

El tráfico público entra por un balanceador de capa 7 que termina TLS. El tiempo máximo de espera de una petición es de 60 segundos; las operaciones más largas deben ser asíncronas y devolver `202 Accepted` con un identificador para consultar el estado. Las conexiones WebSocket se cierran tras 10 minutos sin mensajes.

## Reglas de firewall

Por defecto, ningún servicio acepta tráfico de otro: cada comunicación se habilita con una política de red declarada en `network-policy.yaml`. El acceso a internet desde los servicios sale por un proxy de egreso con lista de dominios permitidos, y agregar un dominio a esa lista lleva una revisión de seguridad.
