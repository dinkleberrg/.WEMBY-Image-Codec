#include <iostream>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <opencv2/opencv.hpp>
//#include <opencv2/core/core.hpp>
//#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc.hpp>

#define Q_BASE_DEFAULT 8.0f
#define STAGES_DEFAULT 4

using namespace cv;
using namespace std;

typedef struct {
	int symbol;
	uint64_t freq;
	int left, right;
} HuffNode;

typedef struct {
	uint32_t code;
	uint8_t len;
} HuffCode;

void write_bitstream(uint64_t* bit_acc, size_t* byte_idx, int* bit_count, const float* arr, 
						const HuffCode* table, int min, size_t count, uint8_t* bitstream) {
	for (size_t i = 0; i < count; i++) {
		HuffCode hc = table[(int)arr[i] - min];

		*bit_acc = (*bit_acc << hc.len) | (uint64_t)hc.code;
		*bit_count += hc.len;

		while(*bit_count >= 8) {
			*bit_count -= 8;
			bitstream[(*byte_idx)++] = (uint8_t)(*bit_acc >> *bit_count);
		}
	}
}

void get_huff_codes(const HuffNode* nodes, int idx, uint32_t code, uint8_t len, HuffCode* table, int min) {
	if (nodes[idx].left == -1 && nodes[idx].right == -1) {
		table[nodes[idx].symbol - min] = HuffCode{code, (uint8_t)(len ? len : 1)};
		return;
	}

	if (nodes[idx].left != -1) {
		get_huff_codes(nodes, nodes[idx].left, (code << 1), len + 1, table, min);
	}

	if (nodes[idx].right != -1) {
		get_huff_codes(nodes, nodes[idx].right, (code << 1) | 1, len + 1, table, min);
	}
}

int compare_nodes(const void* a, const void* b) {
	HuffNode* arg1 = (HuffNode*)a;
	HuffNode* arg2 = (HuffNode*)b;

	if (arg1->freq < arg2->freq) return -1;
	if (arg1->freq > arg2->freq) return 1;
	if (arg1->symbol < arg2->symbol) return -1;
	if (arg1->symbol > arg2->symbol) return 1;
	return 0;
}

void update_huff_hist(uint32_t* hist, const float* arr, size_t count, int min) {
	for (size_t i = 0; i < count; i++) {
		hist[(int)arr[i] - min]++;
	}
}

void update_huff_minmax(const float* arr, size_t count, int* min, int* max) {
	for (size_t i = 0; i < count; i++) {
		if ((int)arr[i] < *min) *min = arr[i];
		if ((int)arr[i] > *max) *max = arr[i]; 
	}
}

int main(int argc, char* argv[])
{
	int   j, k, width, height;
	int** image_in, ** image_out;

	float Q_BASE;
	int STAGES;
	if (argc < 3) {
		printf("Quantization Step Q (arg 2)\n"
				"and Number of Subband Stages (arg 3)\n"
				"not specified, using default values\n"
				"Q = 8.0, S = 4\n");
		Q_BASE = (float)Q_BASE_DEFAULT;
		STAGES = (int)STAGES_DEFAULT;
	} else {
		Q_BASE = (float)strtof(argv[2], NULL);
		STAGES = (int)strtol(argv[3], NULL, 10);
	}

/****************************/
/* Some OpenCV here */
/********************/

	Mat M_in = imread(argv[1]);
	Mat_<uchar> M_in_g(M_in.rows, M_in.cols);
	cvtColor(M_in, M_in_g, COLOR_BGR2GRAY);
	//cout << "height" << M_in_g.rows << endl;

	String windowName1 = "Input Image"; //Name of the window

	cv::namedWindow(windowName1); // Create a window

	cv::imshow(windowName1, M_in_g); // Show our image inside the created window.

	cv::waitKey(0); // Wait for any keystroke in the window

	cv::destroyWindow(windowName1); //destroy the created window

	height = M_in_g.rows;
	width = M_in_g.cols;

	/********************************************************************/

	image_in = (int**)calloc(height, sizeof(int*));
	if (!image_in)
	{
		printf("Error: Can't allocate memmory!\n");
		return(1);
	}

	image_out = (int**)calloc(height, sizeof(int*));
	if (!image_out)
	{
		printf("Error: Can't allocate memmory!\n");
		return(1);
	}

	for (j = 0; j < height; j++)
	{
		image_in[j] = (int*)calloc(width, sizeof(int));
		if (!image_in[j])
		{
			printf("Error: Can't allocate memmory!\n");
			return(1);
		}

		image_out[j] = (int*)calloc(width, sizeof(int));
		if (!image_out[j])
		{
			printf("Error: Can't allocate memmory!\n");
			return(1);
		}

	}

	for (j = 0; j < height; j++)
		for (k = 0; k < width; k++)
			image_in[j][k] = M_in_g(j, k);


	/********************************************************************/
	/* Image Processing begins                                          */
	/********************************************************************/

	/* 	LeGall 5/3 filters
		LP: (-1/4, 1/2, 3/2, 1/2, -1/4) k bounds -2 to 2
		HP: (1/4, -1/2, 1/4)			k bounds -1 to 1
	*/

	float LPkern_f[5] = {-0.25f, 0.5f, 1.5f, 0.5f, -0.25f};
	float HPkern_f[3] = {0.25f, -0.5f, 0.25f};

	size_t plane_size = (size_t)width * height;
	int stages = STAGES;

	float* interLP_f = (float*)malloc(sizeof(float) * plane_size);
	float* interHP_f = (float*)malloc(sizeof(float) * plane_size);

	float* yLL_f = (float*)malloc(sizeof(float) * plane_size);
	float* yLH_f = (float*)malloc(sizeof(float) * plane_size);
	float* yHH_f = (float*)malloc(sizeof(float) * plane_size);
	float* yHL_f = (float*)malloc(sizeof(float) * plane_size);
	size_t ll_count = 0, lh_count = 0, hh_count = 0, hl_count = 0;

	//symmetry allows definition of a single value
	#define LEGALL_LOW_K 2
	#define LEGALL_HIGH_K 1

	int cur_w = width;
	int cur_h = height;
	size_t lh_offset = 0;
	size_t hh_offset = 0;
	size_t hl_offset = 0;

	/*	Main loop to perform
		recursive subband splitting
	*/
	for (int s = 0; s < stages; s++) {
		int even_w = (cur_w + 1) / 2;
		int odd_w = cur_w / 2;
		int even_h = (cur_h + 1) / 2;
		int odd_h = cur_h / 2;

		float* cur_LH_f = yLH_f + lh_offset;
		float* cur_HH_f = yHH_f + hh_offset;
		float* cur_HL_f = yHL_f + hl_offset;

		/*	perform convolution horizontally
			for both low/high pass filters
			to get intermediate arrays
		*/
		for (int j = 0; j < cur_h; j++) {
			for (int i = 0; i < even_w; i++) {
				int src_i = 2 * i;
				float sum = 0.0f;
				for (int k = src_i - (int)(LEGALL_LOW_K); k <= src_i + (int)LEGALL_LOW_K; k++) {
					int idx = (k < 0 || k > cur_w - 1) ? src_i : k;
					float val = (s == 0) ? (float)image_in[j][idx] : yLL_f[idx*cur_h+j];
					sum += val * LPkern_f[src_i - k + LEGALL_LOW_K];   
				}
				interLP_f[i*cur_h+j] = sum;
			}

			for (int i = 0; i < odd_w; i++) {
				int src_i = 2 * i + 1;
				float sum = 0.0f;
				for (int k = src_i - (int)(LEGALL_HIGH_K); k <= src_i + (int)LEGALL_HIGH_K; k++) {
					int idx = (k < 0 || k > cur_w - 1) ? src_i : k;
					float val = (s == 0) ? (float)image_in[j][idx] : yLL_f[idx*cur_h+j];
					sum += val * HPkern_f[src_i - k + LEGALL_HIGH_K];   
				}
				interHP_f[i*cur_h+j] = sum;
			}
		}

		/* 	perform vertical convolution
			for every filter combination
			LL, LH, HH, HL in stage
		*/
		for (int i = 0; i < even_w; i++) {
			//LL
			for (int j = 0; j < even_h; j++) {
				int src_j = 2 * j;
				float sum = 0.0f;
				for (int k = src_j - (int)(LEGALL_LOW_K); k <= src_j + (int)LEGALL_LOW_K; k++) {
					int idx = i*cur_h+((k < 0 || k > cur_h - 1) ? src_j : k);
					sum += interLP_f[idx] * LPkern_f[src_j - k + LEGALL_LOW_K];   
				}
				yLL_f[i*even_h+j] = sum;
				ll_count++;
			}
			//LH
			for (int j = 0; j < odd_h; j++) {	
				int src_j = 2 * j + 1;
				float sum = 0.0f;
				for (int k = src_j - (int)(LEGALL_HIGH_K); k <= src_j + (int)LEGALL_HIGH_K; k++) {
					int idx = i*cur_h+((k < 0 || k > cur_h - 1) ? src_j : k);
					sum += interLP_f[idx] * HPkern_f[src_j - k + LEGALL_HIGH_K];   
				}
				cur_LH_f[i*odd_h+j] = sum;
				lh_count++;
			}
		}
		for (int i = 0; i < odd_w; i++) {
			//HL
			for (int j = 0; j < even_h; j++) {
				int src_j = 2 * j;
				float sum = 0.0f;
				for (int k = src_j - (int)(LEGALL_LOW_K); k <= src_j + (int)LEGALL_LOW_K; k++) {
					int idx = i*cur_h+((k < 0 || k > cur_h - 1) ? src_j : k);
					sum += interHP_f[idx] * LPkern_f[src_j - k + LEGALL_LOW_K];   
				}
				cur_HL_f[i*even_h+j] = sum;
				hl_count++;
			}
			//HH
			for (int j = 0; j < odd_h; j++) {
				int src_j = 2 * j + 1;
				float sum = 0.0f;
				for (int k = src_j - (int)(LEGALL_HIGH_K); k <= src_j + (int)LEGALL_HIGH_K; k++) {
					int idx = i*cur_h+((k < 0 || k > cur_h - 1) ? src_j : k);
					sum += interHP_f[idx] * HPkern_f[src_j - k + LEGALL_HIGH_K];   
				}
				cur_HH_f[i*odd_h+j] = sum;
				hh_count++;
			}
		}

		float Q = Q_BASE * powf(4.0f, (float)s);
		size_t lh_sz = (size_t)even_w * odd_h;
		size_t hh_sz = (size_t)odd_w * odd_h;
		size_t hl_sz = (size_t)odd_w * even_h;

		for (size_t i = 0; i < lh_sz; i++) cur_LH_f[i] = roundf(cur_LH_f[i] / Q);
		for (size_t i = 0; i < hh_sz; i++) cur_HH_f[i] = roundf(cur_HH_f[i] / (Q * 1.5f));
		for (size_t i = 0; i < hl_sz; i++) cur_HL_f[i] = roundf(cur_HL_f[i] / Q);

		lh_offset += lh_sz;
		hh_offset += hh_sz;
		hl_offset += hl_sz;
		cur_w = even_w;
		cur_h = even_h;
	}

	//perform quantization
	ll_count = (size_t)cur_w * cur_h;
	float Q_ll = Q_BASE * powf(4.0f, (float)(stages - 1)) * 0.25f;
	if (Q_ll < 1.0f) Q_ll = 1.0f;
	for (size_t i = 0; i < ll_count; i++) {
		yLL_f[i] = roundf(yLL_f[i] / Q_ll);
	}

	//huffman coding

	int huff_min = (int)yLL_f[0];
	int huff_max = (int)yLL_f[0];

	update_huff_minmax(yLL_f, ll_count,			&huff_min, &huff_max);
	update_huff_minmax(yLH_f, lh_count,	&huff_min, &huff_max);
	update_huff_minmax(yHH_f, hh_count,	&huff_min, &huff_max);
	update_huff_minmax(yHL_f, hl_count,	&huff_min, &huff_max);

	uint32_t* huff_hist = (uint32_t*)calloc(huff_max - huff_min + 1, sizeof(uint32_t));

	update_huff_hist(huff_hist, yLL_f, ll_count, huff_min);
	update_huff_hist(huff_hist, yLH_f, lh_count, huff_min);
	update_huff_hist(huff_hist, yHH_f, hh_count, huff_min);
	update_huff_hist(huff_hist, yHL_f, hl_count, huff_min);

	int num_nodes = 0;
	HuffNode* nodes = (HuffNode*)malloc(sizeof(HuffNode) * (2 * (size_t)(huff_max - huff_min + 1) - 1));

	for (int i = 0; i < huff_max - huff_min + 1; i++) {
		if (huff_hist[i] > 0) {
			nodes[num_nodes++] = HuffNode{
				huff_min + i,
				huff_hist[i],
				-1, 
				-1
			};
		}
	}

	qsort(nodes, num_nodes, sizeof(HuffNode), compare_nodes);

	int leaf_idx = 0;
	int parent_read = num_nodes;
	int parent_write = num_nodes;

	while ((num_nodes - leaf_idx) + (parent_write - parent_read) > 1) {
		int picked[2];
		for (int k = 0; k < 2; k++) {
			bool leaf_avail = leaf_idx < num_nodes; 
			bool parent_avail = parent_read < parent_write;

			if (leaf_avail && (!parent_avail || nodes[leaf_idx].freq <= nodes[parent_read].freq)) {
				picked[k] = leaf_idx++;
			} else {
				picked[k] = parent_read++;
			}
		}

		nodes[parent_write++] = HuffNode{
			0,
			nodes[picked[0]].freq + nodes[picked[1]].freq,
			picked[0],
			picked[1]
		};
	}
	int root_idx = parent_write - 1;

	HuffCode* table = (HuffCode*)calloc((size_t)(huff_max - huff_min + 1), sizeof(HuffCode));
	get_huff_codes(nodes, root_idx, 0, 0, table, huff_min);

	size_t total_bits = 0;
	for (int i = 0; i < num_nodes; i++) {
		int sym = nodes[i].symbol;
		uint8_t len = table[sym - huff_min].len;
		total_bits += (size_t)nodes[i].freq * len;
	}
	size_t bytes = (total_bits + 7) / 8;
	
	uint8_t* bitstream = (uint8_t*)malloc(bytes);

	uint64_t bit_acc = 0;
	size_t byte_idx = 0;
	int bit_count = 0;

	write_bitstream(&bit_acc, &byte_idx, &bit_count, yLL_f, table, huff_min, ll_count, bitstream);
	write_bitstream(&bit_acc, &byte_idx, &bit_count, yLH_f, table, huff_min, lh_count, bitstream);
	write_bitstream(&bit_acc, &byte_idx, &bit_count, yHH_f, table, huff_min, hh_count, bitstream);
	write_bitstream(&bit_acc, &byte_idx, &bit_count, yHL_f, table, huff_min, hl_count, bitstream);

	if (bit_count > 0) {
		bitstream[byte_idx++] = (uint8_t)(bit_acc << (8 - bit_count));
	}

	FILE* fp = fopen("out.wmby", "wb");
	if (fp) {
		uint32_t w = (uint32_t)width;
		uint32_t h = (uint32_t)height;
		uint32_t st = (uint32_t)stages;
		float Q_base = Q_BASE;
		uint32_t n_syms = (uint32_t)num_nodes;
		uint64_t b_len = (uint64_t)byte_idx;

		fwrite("WMBY", 1, 4, fp);
		fwrite(&w, sizeof(uint32_t), 1, fp);
		fwrite(&h, sizeof(uint32_t), 1, fp);
		fwrite(&st, sizeof(uint32_t), 1, fp);
		fwrite(&Q_base, sizeof(float), 1, fp);
		fwrite(&n_syms, sizeof(uint32_t), 1, fp);
		fwrite(&b_len, sizeof(uint64_t), 1, fp);

		for (int i = 0; i < num_nodes; i++) {
			int32_t sym = (int32_t)nodes[i].symbol;
			uint64_t freq = nodes[i].freq;
			fwrite(&sym, sizeof(int32_t), 1, fp);
			fwrite(&freq, sizeof(uint64_t), 1, fp);
		}

		fwrite(bitstream, 1, byte_idx, fp);
		fclose(fp);
	}

	free(interLP_f);
	free(interHP_f);
	free(yLL_f);
	free(yLH_f);
	free(yHH_f);
	free(yHL_f);
	free(nodes);
	free(bitstream);
	free(huff_hist);
	free(table);

	/********************************************************************/
	/* Image Processing ends                                          */
	/********************************************************************/

	for (j = 0; j < height; j++)
	{
		free(image_in[j]);
		free(image_out[j]);
	}
	free(image_in);
	free(image_out);

	return 0;
}