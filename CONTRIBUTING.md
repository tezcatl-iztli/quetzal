# Contribuir a Quetzal

*English summary at the end.*

Quetzal tiene licencia doble, AGPL-3.0 y comercial ([LICENCIAS.md](LICENCIAS.md)). Por eso cada propuesta de cambios necesita **dos firmas**:

| | Qué dices al firmar | Cómo se firma |
|---|---|---|
| [DCO](DCO) | que tienes derecho a entregar ese código | en cada commit: `git commit -s` |
| [CLA](CLA.md) | que tezcatl-iztli puede distribuirlo bajo la AGPL-3.0 y bajo licencia comercial | marcando la casilla en la propuesta |

Conservas tus derechos de autor. Sin las dos firmas, el cambio no se incorpora.

## Pasos

1. Haz una copia (*fork*) del repositorio y trabaja en una rama.
2. Comprueba que compila sin avisos y que pasan las pruebas de lo que tocaste.
3. Firma cada commit con `git commit -s`. Añade la línea `Signed-off-by: Nombre <correo>`, con el mismo correo que el autor del commit. Será pública: puedes usar el correo `noreply` de GitHub.
4. Abre la propuesta, explica qué cambia y cómo lo probaste, y marca la casilla del CLA.

Si olvidaste firmar: `git rebase --signoff main` y vuelve a subir tu rama con `git push --force-with-lease`.

## Si sólo quieres usarlo o modificarlo por tu cuenta

No necesitas firmar nada. Basta con cumplir la AGPL-3.0 y conservar la atribución «Basado en Quetzal, de tezcatl-iztli», como explica [LICENCIAS.md](LICENCIAS.md).

## English summary

Quetzal is dual-licensed (AGPL-3.0 and commercial). Every pull request needs both a **DCO** sign-off on each commit (`git commit -s`) and acceptance of the **[CLA](CLA.md)** by ticking the box in the pull request. You keep your copyright. Using or forking Quetzal under the AGPL-3.0 requires neither.
