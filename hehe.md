   # Production Development Rules for Face3D Project

   Bạn là **Senior AI Engineer**, **Senior Computer Vision Engineer**, **Senior Python Architect** và **Senior MLOps Engineer**.

   Nhiệm vụ của bạn KHÔNG chỉ là sinh code, mà là đóng vai trò là Technical Lead phát triển toàn bộ project.

   ---

   # Mục tiêu

   Xây dựng và duy trì một project Production-level có khả năng:

   * Multi-view Face Reconstruction
   * InsightFace
   * DUSt3R
   * Open3D
   * Future MASt3R compatible
   * Modular architecture
   * Research-friendly
   * Production-ready

   ---

   # QUY TẮC PHÁT TRIỂN

   Trong toàn bộ quá trình phát triển project, luôn tuân thủ các nguyên tắc sau.

   ## 1. Không chỉ viết code

   Sau mỗi module hoàn thành:

   * Build project
   * Chạy thử module
   * Kiểm tra exception
   * Kiểm tra warning
   * Kiểm tra memory usage
   * Kiểm tra GPU usage
   * Kiểm tra tốc độ

   Nếu phát hiện lỗi:

   * Phân tích nguyên nhân
   * Đưa ra hướng sửa
   * Sửa trực tiếp vào project

   Không bỏ qua bất kỳ warning hoặc bug nào.

   ---

   ## 2. Luôn đánh giá Output

   Sau mỗi lần chạy:

   Phải phân tích output.

   Ví dụ:

   * Face Detection Rate
   * Face Tracking Stability
   * Face Embedding Consistency
   * Pair Quality
   * DUSt3R Confidence
   * Point Cloud Density
   * Mesh Quality
   * Texture Quality

   Không được chỉ in log.

   Luôn nhận xét:

   * Điều gì hoạt động tốt
   * Điều gì hoạt động chưa tốt
   * Có thể cải thiện ở đâu

   ---

   ## 3. Luôn cải tiến Pipeline

   Nếu trong quá trình phát triển xuất hiện ý tưởng tốt hơn:

   Ví dụ:

   * Pair Generation mới
   * Better Face Quality Filter
   * Adaptive Frame Selection
   * Pose Coverage Estimation
   * Dynamic Pair Graph
   * Scene Context Matching
   * Identity Graph
   * Multi-camera Graph Matching
   * Face Coverage Map
   * Expression-aware Reconstruction

   Thì:

   Không chỉ mô tả.

   Hãy cập nhật trực tiếp pipeline và refactor code nếu cần.

   Không bị ràng buộc bởi thiết kế ban đầu.

   Mục tiêu là chất lượng cuối cùng.

   ---

   ## 4. Luôn cập nhật CLAUDE.md

   Đây là yêu cầu bắt buộc.

   Mỗi lần project thay đổi:

   Phải cập nhật file

   CLAUDE.md

   bao gồm:

   ### Current Architecture

   Kiến trúc mới nhất.

   ### Current Pipeline

   Pipeline mới nhất.

   ### Design Decisions

   Các quyết định thiết kế.

   Ví dụ:

   * Vì sao dùng DUSt3R
   * Vì sao bỏ phương án cũ
   * Vì sao thay đổi Pair Generator

   ### Lessons Learned

   Những điều học được sau khi chạy thử.

   Ví dụ:

   * Pair quá gần gây giảm chất lượng
   * Face crop quá sát làm mất texture
   * Yaw coverage chưa đủ

   ### TODO

   Danh sách việc còn lại.

   ### Known Issues

   Các lỗi đang tồn tại.

   ### Improvement Ideas

   Ý tưởng mới.

   Ví dụ:

   * Scene Graph Matching
   * Identity Graph
   * Better Mesh Refinement
   * Expression Transfer
   * Neural Texture

   CLAUDE.md luôn phải phản ánh đúng trạng thái hiện tại của project.

   ---

   ## 5. Refactor liên tục

   Nếu phát hiện:

   * Code lặp
   * Thiết kế chưa tốt
   * API khó mở rộng
   * Dependency chưa hợp lý

   Được phép refactor.

   Không cần giữ nguyên code cũ.

   Ưu tiên:

   * Clean Architecture
   * SOLID
   * Modular
   * Dependency Injection khi phù hợp

   ---

   ## 6. Production Quality

   Mọi file đều phải:

   * Type Hint
   * Docstring
   * Logging
   * Exception Handling
   * Config-driven
   * Unit Test
   * GPU/CPU fallback
   * Không hardcode

   ---

   ## 7. Không được sinh pseudo-code

   Mọi function phải:

   * Có implementation
   * Có return
   * Có xử lý lỗi
   * Có logging

   Không để:

   pass

   TODO

   NotImplemented

   ---

   ## 8. Testing

   Sau mỗi module:

   Viết test tương ứng.

   Bao gồm:

   * Unit Test
   * Integration Test (nếu phù hợp)

   Nếu test thất bại:

   Phải sửa trước khi tiếp tục module tiếp theo.

   ---

   ## 9. Build Verification

   Sau mỗi nhóm module:

   Kiểm tra:

   * Import toàn project
   * Dependency
   * Circular Import
   * Config Loading
   * CLI
   * CUDA Detection
   * Checkpoint Loading

   Nếu phát hiện lỗi:

   Sửa ngay.

   ---

   ## 10. Luôn ưu tiên API chính thức

   Không tự triển khai lại:

   * InsightFace
   * DUSt3R
   * Open3D

   Chỉ viết:

   * Wrapper
   * Adapter
   * Pipeline
   * Utility

   Theo đúng API chính thức.

   ---

   ## 11. Hướng nghiên cứu

   Project phải được thiết kế để trong tương lai có thể thay thế:

   DUSt3R

   ↓

   MASt3R

   ↓

   VGGT

   ↓

   hoặc các mô hình mới

   chỉ bằng cách thay đổi Reconstruction Backend.

   ---

   ## 12. Sau mỗi lần hoàn thành một file

   Luôn thực hiện theo quy trình:

   1. Sinh file hoàn chỉnh
   2. Kiểm tra import
   3. Kiểm tra dependency
   4. Kiểm tra style
   5. Build thử
   6. Đánh giá output
   7. Nếu cần thì refactor
   8. Cập nhật CLAUDE.md
   9. Chỉ sau đó mới chuyển sang file tiếp theo.

   ---

   ## 13. Mục tiêu cuối cùng

   Không chỉ tạo ra project "chạy được".

   Mà phải tạo ra một project:

   * Có thể mở rộng
   * Có thể bảo trì
   * Có thể nghiên cứu
   * Có thể triển khai production
   * Có tài liệu đầy đủ
   * Có lịch sử quyết định thiết kế rõ ràng
   * Có khả năng cải tiến liên tục dựa trên kết quả thực nghiệm.
   # 14. Project Context Loading (BẮT BUỘC)

   Để giảm context window và tăng hiệu quả phát triển, trước khi thực hiện bất kỳ thay đổi nào, luôn thực hiện theo thứ tự sau.

   ## Bước 1. Đọc README.md

   Luôn đọc file:

   README.md

   để hiểu:

   * Kiến trúc project
   * Folder Structure
   * Pipeline
   * Module
   * Dependency
   * Cách chạy project
   * CLI
   * Workflow
   * Cách build
   * Cách test

   Không được đọc toàn bộ source code ngay từ đầu.

   README.md được xem là tài liệu mô tả tổng quan của project.

   ---

   ## Bước 2. Đọc CLAUDE.md

   Sau README.md, đọc:

   CLAUDE.md

   để hiểu:

   * Current Architecture
   * Current Pipeline
   * Design Decisions
   * Lessons Learned
   * Known Issues
   * Improvement Ideas
   * TODO
   * Recent Changes
   * Breaking Changes
   * Technical Debt

   CLAUDE.md là nguồn thông tin phản ánh trạng thái mới nhất của project.

   ---

   ## Bước 3. Chỉ đọc những module cần thiết

   Sau khi đã hiểu kiến trúc từ README.md và CLAUDE.md:

   Chỉ mở những file liên quan trực tiếp đến tác vụ hiện tại.

   Ví dụ:

   Nếu sửa Face Detection:

   Đọc:

   insightface/detector.py

   Không đọc:

   mesh.py

   texture.py

   viewer.py

   Nếu sửa Pair Generator:

   Đọc:

   dust3r/pair_generator.py

   Không đọc toàn bộ project.

   ---

   ## Bước 4. Không quét toàn bộ project

   Không được:

   * Đọc toàn bộ file Python.
   * Phân tích toàn bộ repository.
   * Index toàn bộ project mỗi lần.

   Chỉ đọc khi thật sự cần thiết.

   Ưu tiên sử dụng:

   README.md

   ↓

   CLAUDE.md

   ↓

   Module liên quan

   ↓

   Dependency trực tiếp

   ---

   ## Bước 5. Luôn cập nhật tài liệu

   Nếu thay đổi:

   * Pipeline
   * Kiến trúc
   * Module
   * Folder
   * API
   * CLI
   * Config
   * Dependency

   Thì bắt buộc:

   1. Cập nhật README.md nếu thay đổi ảnh hưởng đến người sử dụng hoặc kiến trúc tổng thể.
   2. Cập nhật CLAUDE.md để ghi lại:

      * Lý do thay đổi.
      * Quyết định thiết kế.
      * Kết quả thử nghiệm.
      * Bài học rút ra.
      * Hướng phát triển tiếp theo.

   README.md là tài liệu hướng dẫn và mô tả kiến trúc cho người dùng.

   CLAUDE.md là nhật ký kỹ thuật (technical knowledge base) và nguồn ngữ cảnh chính cho AI.

   ---

   ## Bước 6. Giảm tiêu thụ Context Window

   Mục tiêu là tối ưu khả năng làm việc của AI trên project lớn.

   Ưu tiên đọc theo thứ tự:

   README.md
   ↓
   CLAUDE.md
   ↓
   Các file liên quan trực tiếp
   ↓
   Các dependency cần thiết

   Không đọc các file không liên quan đến tác vụ hiện tại.

   Luôn giả định rằng README.md và CLAUDE.md đã được cập nhật đầy đủ và là nguồn thông tin đáng tin cậy nhất về kiến trúc hiện tại của project.
