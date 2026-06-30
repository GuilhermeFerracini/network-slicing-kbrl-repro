# Reprodução do baseline KBRL para alocação de recursos em RAN slicing

Reprodução reduzida e análise crítica do *baseline* **KBRL** (RL baseado em modelo com *kernels*) para alocação de recursos em *network slicing*, proposto por **Alcaraz et al. (2023)**. Trabalho desenvolvido para a **Mostra de Projetos em IA — Workshop de Inteligência Artificial, ICT/UNIFESP**.

> Este repositório é derivado do simulador de código aberto dos autores: <https://github.com/jjalcaraz-upct/network-slicing> (licença MIT). O artigo original e o simulador são os créditos centrais deste trabalho — veja [Créditos](#créditos-e-licença).

## O que este projeto faz

Reproduz, em **escala reduzida** e em ambiente **contêinerizado**, a comparação entre o KBRL e *baselines* de RL livre de modelo (SAC, TD3, PPO2) no cenário-base do simulador (5 fatias eMBB, 200 RBs). Confirma a conclusão do artigo — o KBRL mantém a violação de SLA próxima de zero usando menos recursos — e documenta achados próprios de engenharia e custo computacional.

O relatório completo está em [`report/relatorio_final_kbrl.pdf`](report/relatorio_final_kbrl.pdf).

## Estrutura do repositório

```
.
├── Dockerfile                         # imagem reprodutível (Python 3.6, versões fixas)
├── experiments_kbrl.py                # campanha do KBRL (config reduzida)
├── experiments_rl.py                  # campanha dos baselines DRL (config reduzida)
├── plot_results.py                    # gera as figuras de comparação
├── channel_models.py                  # (inclui correção do bug determinístico — ver abaixo)
├── gym-ran_slice/                     # ambiente Gym do simulador (instalável com pip -e)
├── datasets/                          # traços de canal usados pelo simulador
├── figures/                           # figuras geradas (resultado da comparação)
├── report/                            # relatório final (PDF)
├── results/                           # .npz por execução — LOCAL, não versionado (ver "Como reproduzir")
└── LICENSE                            # MIT (do simulador original)
```

## Ambiente e reprodutibilidade

A pilha original é antiga e fortemente acoplada (Stable-Baselines 2.10.1 → TensorFlow 1.9.0 → Python 3.6), por isso tudo roda em Docker com versões fixas.

```bash
# construir a imagem
docker build -t ranslice .

# subir um contêiner persistente com o repositório montado
docker run -d --name ranslice -v "$PWD":/work -w /work ranslice sleep infinity

# instalar o ambiente Gym do simulador (uma vez)
docker exec ranslice pip install -e gym-ran_slice
```

**Hardware de referência:** Intel Core i7-8750H, 7.7 GiB RAM (somente CPU).
**Sementes:** determinísticas (semente = índice da execução).

## Como reproduzir

> ⚠️ Para manter este repositório leve, a pasta `results/` **não é versionada**. Os `.npz` de baseline dos autores estão no [repositório upstream](https://github.com/jjalcaraz-upct/network-slicing) — copie a pasta `results/` de lá (ou rode os experimentos abaixo) antes de plotar. O *plotter* faz a média sobre **todos** os arquivos da pasta, então faça backup antes de gerar dados próprios para não misturar (`cp -r results results_AUTORES`).

Configuração reduzida usada neste trabalho:

- **KBRL** (`experiments_kbrl.py`): `STEPS=5040`, `RUNS=3`, cenário `0`, `accuracy_list=[[0.97,0.99],[0.99,0.999]]` → pastas `KBRL_97` e `KBRL_99`.
- **DRL** (`experiments_rl.py`): `TRAIN_STEPS=5120`, `EVALUATION_STEPS=512`, `RUNS=3`, algoritmos `{SAC, TD3, PPO2}`, `PENALTY=1000`.
- **Plot** (`plot_results.py`): `END=5000`, `WINDOW=100`, `algo_names=['PPO2','SAC','TD3','KBRL_97','KBRL_99']`.

```bash
docker exec ranslice python experiments_kbrl.py
docker exec ranslice python experiments_rl.py
docker exec ranslice python plot_results.py 0      # gera figures/subplots_0.png
```

## Resultado

Mesmo em escala reduzida, o KBRL é *Pareto*-dominante: menos violações de SLA **e** menos recursos que todos os *baselines* DRL.

![Comparação KBRL vs DRL](figures/subplots_0.png)

| Algoritmo | Violações acum. (média) | Recursos (RBs, aprox.) |
|---|---|---|
| KBRL (δ̄=0.97) | 851 | ~150–160 |
| KBRL (δ̄=0.99) | 1489 | ~150–160 |
| PPO2 | 3158 | ~173–196 |
| TD3 | 5503 | ~173–196 |
| SAC | 5597 | ~173–196 |

## Contribuições próprias

- **Custo computacional do KBRL**: modelo ajustado `T(N) ≈ 0,21·N + 2,25e-5·N²` (s), revelando crescimento **quadrático** no horizonte — divergente da alegação de baixo custo do artigo na escala original.
- **Correção de bug determinístico** em `channel_models.py` (saída de usuário já removido lançava exceção; corrigido com remoção idempotente nas duas classes geradoras).
- **Visibilidade de falhas** na paralelização (migração de `ProcessPoolExecutor.map` para `submit`+`as_completed` com *traceback*).
- **Ambiente totalmente reprodutível** (Docker + versões fixas + sementes).

Mais detalhes e a análise completa estão no [relatório final](report/relatorio_final_kbrl.pdf).

## Créditos e licença

Este trabalho reproduz e se apoia em:

> J. J. Alcaraz, F. Losilla, A. Zanella, and M. Zorzi, "Model-Based Reinforcement Learning With Kernels for Resource Allocation in RAN Slices," *IEEE Transactions on Wireless Communications*, vol. 22, no. 1, pp. 486–501, Jan. 2023. DOI: 10.1109/TWC.2022.3195570.

Simulador original (MIT): <https://github.com/jjalcaraz-upct/network-slicing>.

O código deste repositório mantém a licença **MIT** do projeto original (arquivo [`LICENSE`](LICENSE)), preservando o aviso de copyright dos autores. As contribuições deste trabalho são liberadas sob a mesma licença.

**Autor:** Guilherme de Almeida Ferracini — ICT/UNIFESP.
