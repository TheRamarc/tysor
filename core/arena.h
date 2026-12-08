#pragma once

#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

class Arena {
public:
  Arena(std::size_t blockSize = 64 * 1024);
  ~Arena();

  // Prevent copying and moving to keep pointers stable
  Arena(const Arena &) = delete;
  Arena &operator=(const Arena &) = delete;
  Arena(Arena &&) = delete;
  Arena &operator=(Arena &&) = delete;

  template <typename T, typename... Args> T *allocate(Args &&...args) {
    void *ptr = allocateBytes(sizeof(T), alignof(T));
    T *instance = new (ptr) T(std::forward<Args>(args)...);
    if constexpr (!std::is_trivially_destructible_v<T>) {
      destructors_.push_back(DestructorEntry{
          instance,
          [](void *object) { static_cast<T *>(object)->~T(); },
      });
    }
    return instance;
  }

  void *allocateBytes(std::size_t size, std::size_t alignment);

private:
  struct DestructorEntry {
    void *object;
    void (*destroy)(void *);
  };

  struct Block {
    std::unique_ptr<char[]> data;
    std::size_t size;
    std::size_t used;

    explicit Block(std::size_t size)
        : data(std::make_unique<char[]>(size)), size(size), used(0) {}
  };

  std::vector<Block> blocks_;
  std::vector<DestructorEntry> destructors_;
  std::size_t blockSize_;
};
