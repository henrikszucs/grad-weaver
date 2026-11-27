declare module "gradweaver" {
    export namespace backend {
        export interface ResourceOptions {
            id?: string;
            protocol: string;
        }
        export function addResource(options: ResourceOptions): Promise<void>;
    }

    export namespace layers {
        export class Layer {
            connect(layer: Layer): void;
        }

        export class Flatten extends Layer {
            constructor(options: { shape: number[] });
        }

        export class Dense extends Layer {
            constructor(options: { units: number; activation?: string; kernelInitializer?: any });
        }
    }

    export namespace initializers {
        export class Initializer {}
        export class HeNormal extends Initializer {
            constructor();
        }
    }

    export namespace losses {
        export class Loss {}
        export class MeanSquaredError extends Loss {
            constructor();
        }
    }

    export namespace metrics {
        export class Metric {}
        export class PSNR extends Metric {
            constructor();
        }
    }

    export namespace optimizers {
        export class Optimizer {}
        export class Adam extends Optimizer {
            constructor(options: { learningRate: number });
        }
    }

    export namespace data {
        export class Tensor {
            constructor(data: Float32Array, shape: number[]);
        }

        export interface DatasetOptions {
            seed?: number;
            cacheMemory?: number;
            batch?: number;
            shuffle?: boolean;
        }

        export class Dataset {
            constructor(generator: (data: any) => Promise<{ x: Tensor; y: Tensor }>, options?: DatasetOptions);
            add(data: any): void;
            split(ratio: number): Dataset;
        }
    }

    export namespace model {
        export interface ModelOptions {
            inputs: layers.Layer[];
            outputs: layers.Layer[];
            losses: losses.Loss[];
            metrics: metrics.Metric[];
            lossWeights: number[];
            optimizer: optimizers.Optimizer;
            resources: string[];
        }

        export class Model {
            fit(dataset: data.Dataset, options: FitOptions): Promise<void>;
            evaluate(dataset: data.Dataset): Promise<EvaluationLogs>;
            predict(tensor: data.Tensor): Promise<data.Tensor>;
            export(callback: (chunk: any) => void): Promise<void>;
        }

        export interface FitOptions {
            epochs: number;
            validationData?: data.Dataset;
            callbacks?: {
                onEpochEnd?: (epoch: number, logs: Logs) => void;
            };
        }

        export interface Logs {
            losses: {
                train: number[];
                val: number[];
            };
            metrics: {
                train: number[];
                val: number[];
            };
        }

        export interface EvaluationLogs {
            losses: number[];
            metrics: number[];
        }

        export function create(options: ModelOptions): Promise<Model>;
    }

    const gw: {
        backend: typeof backend;
        layers: typeof layers;
        initializers: typeof initializers;
        losses: typeof losses;
        metrics: typeof metrics;
        optimizers: typeof optimizers;
        data: typeof data;
        model: typeof model;
    };

    export default gw;
}
