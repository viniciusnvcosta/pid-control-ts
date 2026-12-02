# Diagnóstico pós-hoc do benchmark v2

**Onde aparece o custo do PI e quem ganha ou perde com a reconciliação?** O PI original amplia sobretudo a distância entre as pontas. A reconciliação redistribui o erro de forma diferente entre estados e agregado. No braço bruto, por exemplo, MinT(Shrink) reduz o score médio dos estados para ARIMA e eleva o score US. Para QR-L1 as direções se invertem. A média dos estados pode inclusive melhorar quando mais da metade deles piora. Os contrastes por estado, semana, controlador alternativo e US são descritivos. A inferência registrada permanece restrita às famílias A–D do [relatório de resultados](model-benchmarks-v2.md).

## Fonte, pareamento e denominadores

O manifesto oficial tem SHA-256 `d817b687974a4d0c8561d7d353517b06720fb8731dbcae1003725f596b9b02b6`. As 344.736 observações cobrem oito modelos, 57 nós, 63 semanas-alvo de 25/12/2021 a 04/03/2023, quatro reconciliadores e três controladores. Cada comparação usa o mesmo modelo, nó, semana e verdade. Cada média semanal dos estados/DC pesa igualmente 51 folhas, totalizando 3.213 pares por braço. US contribui com 63 pares por braço. Os cinco territórios entram nas somas hierárquicas e aparecem nas tabelas por nó. O [manifesto de diagnóstico](model-benchmarks-v2-diagnostics/diagnostics_manifest.json) identifica os arquivos derivados, e o [manifesto PI](model-benchmarks-v2-diagnostics/pi_manifest.json) identifica a revisão de origem.

## Como o PI altera o score?

Para cada intervalo de pontas L e U com verdade y, usamos a soma de U−L, 10 max(L−y, 0) e 10 max(y−U, 0). Cada parcela é dividida por max(1, média temporal de |y| no nó). A largura física é max(U−L, 0). Se L>U, o conjunto é vazio, a cobertura é zero e ambas as penalidades podem coexistir. Os valores de y, L, U, escala, indicadores de falha e sobreposição estão na [decomposição por observação](model-benchmarks-v2-diagnostics/pi_observations.parquet).

| Controlador | Amplitude assinada escalada | Largura física escalada | Score escalado | Cobertura |
|---|---:|---:|---:|---:|
| Bruto | 1,373 a 4,037 | 1,373 a 4,037 | 2,462 a 5,023 | 0,601 a 0,932 |
| PI original | 9,714 a 11,688 | 9,735 a 11,695 | 10,707 a 12,518 | 0,866 a 0,914 |
| PI normalizado | 2,533 a 5,230 | 2,533 a 5,230 | 3,228 a 5,826 | 0,889 a 0,945 |

Os extremos são de 32 médias por controlador (oito modelos × quatro reconciliadores). O custo de amplitude domina o PI original mesmo com falhas menos frequentes em vários braços. O PI normalizado muda a escala e o ganho integral KI simultaneamente. A contribuição causal de cada mudança permanece indeterminada. A [tabela de níveis](model-benchmarks-v2-diagnostics/pi_levels.csv) permite recuperar os scores absolutos, inclusive US, e a [distribuição dos contrastes](model-benchmarks-v2-diagnostics/pi_delta_quantiles.csv) quantifica a dispersão por nó ou semana.

![Parcelas do score por reconciliador e modelo nas 51 folhas, 63 semanas](model-benchmarks-v2-diagnostics/pi_components.png)

## Como variam as diferenças entre níveis?

Cada diferença é score do reconciliador menos score sem reconciliação no mesmo controlador. Valores negativos favorecem o reconciliador. A tabela mostra MinT(Shrink) bruto. As contagens classificam o sinal da diferença média por estado nas 63 semanas.

| Modelo | Δ estados/DC | Melhoram / empatam / pioram (51) | Δ US |
|---|---:|---:|---:|
| ARIMA | −0,0530 | 25 / 0 / 26 | +0,6898 |
| SARIMA | −0,0710 | 30 / 0 / 21 | +0,5373 |
| DeepAR | +0,0125 | 14 / 0 / 37 | −0,0558 |
| Prophet | −0,0581 | 34 / 0 / 17 | +0,7009 |
| Transformer | +0,0595 | 11 / 0 / 40 | +0,2278 |
| QR-L1 | +0,2369 | 14 / 0 / 37 | −0,2413 |
| DeepAR enhanced | +0,0405 | 23 / 0 / 28 | −0,4553 |
| COVIDhub | +0,0198 | 27 / 0 / 24 | +0,1805 |

Para QR-L1, a penalidade inferior sobe 0,3482 e a superior 0,2624 nas folhas, apesar da contração da amplitude assinada. Em US as penalidades caem 0,4937 e 0,2611. Para COVIDhub bruto, o score US passa de 0,9264 sem reconciliação a 0,9408 com MinT mediana e 1,1069 com MinT(Shrink). No bruto, as diferenças médias das folhas com MinT mediana variam de −0,0029 a +0,0991 entre modelos. Com PI original, vão de −0,0825 a +0,1370 e com PI normalizado, de −0,0189 a +0,2726. Bottom-up preserva exatamente as folhas em todos os controladores, embora altere US. O [painel de diferenças](model-benchmarks-v2-diagnostics/hierarchy_levels.csv) contém todas as contagens e parcelas. A dispersão pode ser examinada por [nó](model-benchmarks-v2-diagnostics/hierarchy_node_deltas.csv), [semana e nível](model-benchmarks-v2-diagnostics/hierarchy_week_deltas.csv) ou [nó e semana](model-benchmarks-v2-diagnostics/hierarchy_observation_deltas.parquet).

![Diferenças pareadas por modelo, controlador e nível; cada ponto resume as mesmas 63 semanas](model-benchmarks-v2-diagnostics/hierarchy_levels.png)

## Que coerência pode ser medida?

Para cada quantil marginal calculamos US menos a soma das 56 folhas. Na janela comum, as previsões de base coincidem com o braço bruto sem reconciliação. As 2.016 combinações de modelo, reconciliador e semana têm resíduos registrados antes e depois do reparo da etapa de reconciliação. Na linha de base (`none`), as duas medições já incorporam os reparos feitos na geração dos quantis. Resíduos ausentes permanecem indefinidos. A tabela mostra máximos absolutos em unidades do alvo, em 504 origens modelo-semana por reconciliador. [Resíduos semanais de quantis](model-benchmarks-v2-diagnostics/hierarchy_quantile_residuals.csv)

| Reconciliador | Pré-reparo da reconciliação, q10 / q50 / q90 | Pós-reparo da reconciliação, q10 / q50 / q90 |
|---|---:|---:|
| Base (none) | 10.581 / 7.909 / 10.789 | 10.581 / 7.909 / 10.789 |
| Bottom-up | <10⁻⁹ nos três | <10⁻⁹ nos três |
| MinT mediana | 6.925 / <10⁻⁹ / 8.086 | 6.925 / <10⁻⁹ / 8.086 |
| MinT(Shrink) | <10⁻⁹ nos três | 831 / 967 / 1.071 |

Durante a janela, há 106 registros de reparo na base QR-L1 e 503 na reconciliação MinT(Shrink). Destes últimos, 325 são QR-L1 (168 estados/DC, 157 territórios), 152 COVIDhub, 17 Prophet e 9 DeepAR enhanced. A concentração de reparos em QR-L1 acompanha uma piora de score médio nas folhas e melhora em US. Prophet também apresenta reparos e a direção se inverte. O pareamento descreve o resultado conjunto de projeção e ordenação. Atribuir mudanças de score especificamente ao reparo exigiria avaliar um contrafactual. [Registros de reparo na janela](model-benchmarks-v2-diagnostics/hierarchy_repairs.csv)

O PI age por nó depois da reconciliação. Em bottom-up, o máximo absoluto do resíduo da ponta superior passa de menos de 10⁻⁹ no bruto para 33.990 com PI original e 6.050 com PI normalizado. As pontas e os quantis marginais permitem medir essas discrepâncias aritméticas. A dependência entre nós e a igualdade entre distribuições de somas exigiriam amostras conjuntas ou uma lei conjunta identificada, ausentes neste pacote. [Resíduos das pontas por controlador](model-benchmarks-v2-diagnostics/hierarchy_interval_residuals.csv)

Na verdade observada, todas as 63 semanas têm US e as 56 folhas disponíveis (zero semanas incompletas). US menos soma das folhas varia de −8 a +602, com mediana +1 e média +12,03. Isso distingue a discrepância da própria verdade final das discrepâncias de previsão. [Resíduos semanais da verdade](model-benchmarks-v2-diagnostics/hierarchy_truth_residuals.csv)

## Relação com resultados anteriores e limites

D29 já registrava que a média de US podia melhorar enquanto a cobertura das folhas piorava no painel bruto de oito forecasters. D31 encontrou pioras de score US para COVIDhub e SARIMA com MinT(Shrink) e ausência de benefício geral nas folhas. A heterogeneidade por modelo e nível em v2 restringe a generalização dessas direções. Todo o painel usa a verdade final revisada. Segundo D15, tanto o PI original quanto o PI normalizado usam informação futura na janela interna que determina a taxa de aprendizado adaptativa do integrador. O PI normalizado fixa a escala externa a partir do prefixo de calibração e mantém essa janela interna. As relações observadas só descrevem este painel, janela e configuração. [Painel anterior](panel-leaves-v1.md) · [Benchmark v1](model-benchmarks-v1.md) · [Decisões D15, D29 e D31](../protocol-decisions.md)

## Reprodução

Com o pacote oficial disponível em `results/model-benchmarks-v2/`, execute na raiz da worktree:

```sh
uv run --no-sync python -m scripts.analysis.model_benchmarks_v2_diagnostics
uv run --no-sync python -m scripts.analysis.model_benchmarks_v2_hierarchy
```

Os scripts verificam a identidade e os hashes dos 3.630 artefatos e escrevem os produtos pós-hoc em `docs/analysis/model-benchmarks-v2-diagnostics/`.
