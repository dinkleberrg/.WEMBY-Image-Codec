#include <iostream>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <opencv2/opencv.hpp>
//#include <opencv2/core/core.hpp>
//#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc.hpp>

typedef struct {
	int symbol;
	uint64_t freq;
	int left, right;
} HuffNode;

int main(int argc, char* argv[]) {
    /*  read from file
        and get header data and 
        image data
    */
    FILE* fp = fopen(argv[1], "rb");
    if (fp == NULL) {
        printf("Error: Invalid file\n");
        return 1;
    }

    char magic[4];
    fread(magic, 1, 4, fp);
    if (strncmp(magic, "WMBY", 4)) {
        printf("Error: Not a .WMBY file");
        return 1;
    }

    uint32_t    width;
	uint32_t    height;
	uint32_t    stages;
	float       Q_base;
	uint32_t    n_syms;
	uint64_t    n_bytes;
    HuffNode*   nodes;
    uint8_t*    bitstream;

    fread(&width,   sizeof(uint32_t),   1, fp);
    fread(&height,  sizeof(uint32_t),   1, fp);
    fread(&stages,  sizeof(uint32_t),   1, fp);
    fread(&Q_base,  sizeof(float),      1, fp);
    fread(&n_syms,  sizeof(uint32_t),   1, fp);
    fread(&n_bytes, sizeof(uint64_t),   1, fp);

    nodes = (HuffNode*)malloc(sizeof(HuffNode) * (2 * n_syms - 1));
    for (int i = 0; i < n_syms; i++) {
        int32_t sym;
        uint64_t freq;
        fread(&sym, sizeof(int32_t), 1, fp);
        fread(&freq, sizeof(uint64_t), 1, fp);
        nodes[i].symbol = (int)sym;
        nodes[i].freq   = freq;
        nodes[i].left   = -1;
        nodes[i].right  = -1;
    }    

    bitstream = (uint8_t*)malloc(n_bytes * sizeof(uint8_t));
    fread(bitstream, 1, n_bytes, fp);

    fclose(fp);
    
    /*  Reconstruct quantized subband image data
        from Huffman codes
    */
	int leaf_idx = 0;
	int parent_read = n_syms;
	int parent_write = n_syms;

	while ((n_syms - leaf_idx) + (parent_write - parent_read) > 1) {
		int picked[2];
		for (int k = 0; k < 2; k++) {
			bool leaf_avail = leaf_idx < n_syms; 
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

    size_t total_pixels = (size_t)width * height;
    int32_t* flat_syms = (int32_t*)malloc(sizeof(int32_t) * total_pixels);

    size_t sym_idx = 0;
    int cur = root_idx;

    for (uint64_t i = 0; i < n_bytes && sym_idx < total_pixels; i++) {
        uint8_t byte = bitstream[i];
        for (int bit = 7; bit >= 0 && sym_idx < total_pixels; bit--) {
            if (n_syms == 1) {
                flat_syms[sym_idx++] = nodes[0].symbol;
                continue;
            }

            int dir = (byte >> bit) & 1;
            cur = (dir == 0) ? nodes[cur].left : nodes[cur].right;

            if (nodes[cur].left == -1 && nodes[cur].right == -1) {
                flat_syms[sym_idx++] = nodes[cur].symbol;
                cur = root_idx;
            }
        }
    }

    free(bitstream);

    /* Retrieve sizes of each stage
    */
    int cur_w = width;
    int cur_h = height;
    size_t lh_count = 0, hh_count = 0, hl_count = 0;

    int* stage_w = (int*)malloc(sizeof(int) * stages);
    int* stage_h = (int*)malloc(sizeof(int) * stages);

    for (int s = 0; s < stages; s++) {
        stage_w[s] = cur_w;
        stage_h[s] = cur_h;

        int even_w  = (cur_w + 1) / 2;
        int odd_w   = cur_w / 2;
        int even_h  = (cur_h + 1) / 2;
        int odd_h   = cur_h / 2;

        lh_count += (size_t)even_w * odd_h;
        hh_count += (size_t)odd_w * odd_h;
        hl_count += (size_t)odd_w * even_h;

        cur_w = even_w;
        cur_h = even_h;
    }
    size_t ll_count = (size_t)cur_w * cur_h;

    int32_t* qLL = flat_syms;
    int32_t* qLH = qLL + ll_count;
    int32_t* qHH = qLH + lh_count;
    int32_t* qHL = qHH + hh_count;

    float* yLL_f = (float*)malloc(sizeof(float) * (size_t)width * height);
    float* yLH_f = (float*)malloc(sizeof(float) * lh_count); 
    float* yHH_f = (float*)malloc(sizeof(float) * hh_count); 
    float* yHL_f = (float*)malloc(sizeof(float) * hl_count); 

    float Q_ll = Q_base * powf(4.0f, (float)(stages - 1)) * 0.25f;
    if (Q_ll < 1.0f) Q_ll = 1.0f;
    for (size_t i = 0; i < ll_count; i++) 
        yLL_f[i] = (float)qLL[i] * Q_ll;

    size_t lh_offset = 0, hh_offset = 0, hl_offset = 0;

    for(int s = 0; s < stages; s++) {
        float Q = Q_base * powf(4.0f, (float)s);

        int even_w  = (stage_w[s] + 1) / 2;
        int odd_w   = stage_w[s] / 2;
        int even_h  = (stage_h[s] + 1) / 2;
        int odd_h   = stage_h[s] / 2;

        for (size_t i = 0; i < (size_t)even_w * odd_h; i++) 
            yLH_f[lh_offset + i] = (float)qLH[lh_offset + i] * Q;
        for (size_t i = 0; i < (size_t)odd_w * odd_h; i++) 
            yHH_f[hh_offset + i] = (float)qHH[hh_offset + i] * (Q * 1.5f);    
        for (size_t i = 0; i < (size_t)odd_w * even_h; i++) 
            yHL_f[hl_offset + i] = (float)qHL[hl_offset + i] * Q; 
            
        lh_offset += (size_t)even_w * odd_h;
        hh_offset += (size_t)odd_w * odd_h;
        hl_offset += (size_t)odd_w * even_h;
    }

    /* 	LeGall 5/3 synthesis filters
        LP: (1/4, 1/2, 1/4)             k bounds -1 to 1
        HP: (1/4, 1/2, -3/2, 1/2, 1/4)	k bounds -1 to 1
    */

	float LPsynth_f[3] = {0.25f, 0.5f, 0.25f};
	float HPsynth_f[5] = {0.25f, 0.5f, -1.5f, 0.5f, 0.25f};
	#define LEGALL_LOW_S 1
	#define LEGALL_HIGH_S 2

    int max = (width > height) ? width : height;
    float* upLP     = (float*)malloc(sizeof(float) * max);
    float* upHP     = (float*)malloc(sizeof(float) * max);
    float* interLP  = (float*)malloc(sizeof(float) * (size_t)width * height);
    float* interHP  = (float*)malloc(sizeof(float) * (size_t)width * height);
    for (int s = (int)stages - 1; s >= 0; s--) {
        int even_w  = (stage_w[s] + 1) / 2;
        int odd_w   = stage_w[s] / 2;
        int even_h  = (stage_h[s] + 1) / 2;
        int odd_h   = stage_h[s] / 2;

        lh_offset -= (size_t)even_w * odd_h;
        hh_offset -= (size_t)odd_w * odd_h;
        hl_offset -= (size_t)odd_w * even_h;

        float* cur_LH_f = yLH_f + lh_offset;
        float* cur_HH_f = yHH_f + hh_offset;
        float* cur_HL_f = yHL_f + hl_offset;

        for (int i = 0; i < even_w; i++) {
            memset(upLP, 0, sizeof(float) * stage_h[s]);
            memset(upHP, 0, sizeof(float) * stage_h[s]);

            for (int j = 0; j < even_h; j++) {
                upLP[2 * j] = yLL_f[i*even_h + j];
            }
            for (int j = 0; j < odd_h; j++) {
                upHP[2 * j + 1] = cur_LH_f[i*odd_h + j];
            }

            for (int j = 0; j < stage_h[s]; j++) {
                float sum = 0.0f;
                for (int k = j - (int)(LEGALL_LOW_S); k <= j + (int)LEGALL_LOW_S; k++) {
                    int idx = k;
                    if (stage_h[s] == 1) {
                        idx = 0;
                    } else {
                        if (idx < 0) idx = -idx;
                        if (idx >= stage_h[s]) idx = 2 * stage_h[s] - 2 - idx;
                    }
                    sum += upLP[idx] * LPsynth_f[j - k + LEGALL_LOW_S];
                }
                for (int k = j - (int)(LEGALL_HIGH_S); k <= j + (int)LEGALL_HIGH_S; k++) {
                    int idx = k;
                    if (stage_h[s] == 1) {
                        idx = 0;
                    } else {
                        if (idx < 0) idx = -idx;
                        if (idx >= stage_h[s]) idx = 2 * stage_h[s] - 2 - idx;
                    }
                    sum += upHP[idx] * HPsynth_f[j - k + LEGALL_HIGH_S];
                }

                interLP[i*stage_h[s] + j] = sum;
            }
        }
        for (int i = 0; i < odd_w; i++) {
            memset(upLP, 0, sizeof(float) * stage_h[s]);
            memset(upHP, 0, sizeof(float) * stage_h[s]);

            for (int j = 0; j < even_h; j++) {
                upLP[2 * j] = cur_HL_f[i*even_h + j];
            }
            for (int j = 0; j < odd_h; j++) {
                upHP[2 * j + 1] = cur_HH_f[i*odd_h + j];
            }

            for (int j = 0; j < stage_h[s]; j++) {
                float sum = 0.0f;
                for (int k = j - (int)(LEGALL_LOW_S); k <= j + (int)LEGALL_LOW_S; k++) {
                    int idx = k;
                    if (stage_h[s] == 1) {
                        idx = 0;
                    } else {
                        if (idx < 0) idx = -idx;
                        if (idx >= stage_h[s]) idx = 2 * stage_h[s] - 2 - idx;
                    }
                    sum += upLP[idx] * LPsynth_f[j - k + LEGALL_LOW_S];
                }
                for (int k = j - (int)(LEGALL_HIGH_S); k <= j + (int)LEGALL_HIGH_S; k++) {
                    int idx = k;
                    if (stage_h[s] == 1) {
                        idx = 0;
                    } else {
                        if (idx < 0) idx = -idx;
                        if (idx >= stage_h[s]) idx = 2 * stage_h[s] - 2 - idx;
                    }
                    sum += upHP[idx] * HPsynth_f[j - k + LEGALL_HIGH_S];
                }

                interHP[i*stage_h[s] + j] = sum;
            }
        }

        for (int j = 0; j < stage_h[s]; j++) {
            memset(upLP, 0, sizeof(float) * stage_w[s]);
            memset(upHP, 0, sizeof(float) * stage_w[s]);

            for (int i = 0; i < even_w; i++) {
                upLP[2 * i] = interLP[i*stage_h[s] + j];
            }
            for (int i = 0; i < odd_w; i++) {
                upHP[2 * i + 1] = interHP[i*stage_h[s] + j];
            }

            for (int i = 0; i < stage_w[s]; i++) {
                float sum = 0.0f;
                for (int k = i - (int)(LEGALL_LOW_S); k <= i + (int)LEGALL_LOW_S; k++) {
                    int idx = k;
                    if (stage_w[s] == 1) {
                        idx = 0;
                    } else {
                        if (idx < 0) idx = -idx;
                        if (idx >= stage_w[s]) idx = 2 * stage_w[s] - 2 - idx;
                    }
                    sum += upLP[idx] * LPsynth_f[i - k + LEGALL_LOW_S];
                }
                for (int k = i - (int)(LEGALL_HIGH_S); k <= i + (int)LEGALL_HIGH_S; k++) {
                    int idx = k;
                    if (stage_w[s] == 1) {
                        idx = 0;
                    } else {
                        if (idx < 0) idx = -idx;
                        if (idx >= stage_w[s]) idx = 2 * stage_w[s] - 2 - idx;
                    }
                    sum += upHP[idx] * HPsynth_f[i - k + LEGALL_HIGH_S];
                }

                yLL_f[i*stage_h[s] + j] = sum;
            }
        }
    }

    int ** image_out = (int**)calloc(height, sizeof(int*));
	for (int j = 0; j < height; j++) {
		image_out[j] = (int*)calloc(width, sizeof(int));
	}

    for (int j = 0; j < (int)height; j++) {
        for (int i = 0; i < (int)width; i++) {
            float val = roundf(yLL_f[(size_t)i * height + j]);
            if (val < 0.0f)     val = 0.0f;
            if (val > 255.0f)   val = 255.0f;
            image_out[j][i] = (int)val;
        }
    }

    cv::Mat_<uchar> M_out(height, width);
	for (int ii = 0; ii < height; ii++)
		for (int jj = 0; jj < width; jj++)
			M_out(ii, jj) = image_out[ii][jj];

	cv::String windowName2 = "Output Image"; //Name of the window

	cv::namedWindow(windowName2); // Create a window

	cv::imshow(windowName2, M_out); // Show our image inside the created window.

	cv::waitKey(0); // Wait for any keystroke in the window

	cv::destroyWindow(windowName2); //destroy the created window


	bool isSuccess = cv::imwrite(argv[2], M_out); //write the image to a file as JPEG
	//bool isSuccess = imwrite("MyOutputImage.png", M_out); //write the image to a file as PNG
	if (isSuccess == false)
	{
		std::cout << "Failed to save the image" << std::endl;
		//cin.get(); //wait for a key press
		return -1;
	}

	for (int j = 0; j < height; j++)
	{
		free(image_out[j]);
	}
	free(image_out);
    free(nodes);
    free(flat_syms);
    free(stage_w);
    free(stage_h);
    free(yLL_f);
    free(yLH_f);
    free(yHH_f);
    free(yHL_f);
    free(upLP);
    free(upHP);
    free(interLP);
    free(interHP);

    return 0;
}